"""Write nlp/train_nli.ipynb, the Colab notebook that fine-tunes the NLI model on nlp/verify/pairs.jsonl.

    python -m nlp.verify.make_notebook

The notebook is self-contained: the pairs are embedded (gzip + base64) and checked by SHA-256, the model and
revision, the seeds and the training values come from nlp/config/settings.yaml (pairs.train, verification.nli).
One "Run all" on a T4: it trains one model per seed, prints each seed's validation scores on the check slice
(projects held out by pairs.py) and their spread, saves the weights of the FIRST seed only (fixed in advance,
whatever the scores), and writes train_report.json beside them in MyDrive/<pairs.train.drive_folder>/.
"""
import base64
import gzip

import nbformat

from nlp.settings import NLP_ROOT, settings
from nlp.verify import nli
from nlp.verify.pairs import PAIRS

NOTEBOOK = NLP_ROOT / "train_nli.ipynb"

INTRO = """# Fine-tune the NLI verifier (Member 2, SPEC step 4)

Runtime → Change runtime type → **T4 GPU**, then **Run all**. Colab asks once for access to Google Drive.

- Training pairs: claims about train-split projects against their records (`nlp/verify/pairs.py`), embedded below.
- Model: `{model}` at revision `{revision}`, three labels (entailment = consistent, neutral = not enough evidence,
  contradiction = contradicting). fp32: the model card says mDeBERTa does not support fp16.
- Seeds {seeds}: one model per seed, each scored on the check slice (projects not used for training).
  **Only the first seed's weights are saved**, chosen before training, not the best one.
- Output: `MyDrive/{folder}/` with `model.safetensors`, `config.json`, the tokenizer and `train_report.json`.
  Copy that folder to `nlp/models/nli-finetuned/` in the repository.
"""

SETUP = """!pip -q install "transformers=={transformers}" "sentencepiece==0.2.3"
"""

CONSTANTS = """MODEL = {model!r}
REVISION = {revision!r}
SEEDS = {seeds!r}
SAVE_SEED = SEEDS[0]          # fixed in advance: the weights of this seed are the ones saved
EPOCHS = {epochs}
LEARNING_RATE = {lr}
BATCH_SIZE = {batch}
MAX_LENGTH = {max_length}
WARMUP_RATIO = {warmup}
WEIGHT_DECAY = {decay}
DRIVE_FOLDER = {folder!r}
PAIRS_SHA256 = {sha!r}
"""

DATA = """import base64, gzip, hashlib, json
PAIRS_GZ_B64 = {blob!r}
raw = gzip.decompress(base64.b64decode(PAIRS_GZ_B64))
assert hashlib.sha256(raw).hexdigest() == PAIRS_SHA256, "the embedded pairs are not the ones this notebook was written for"
pairs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
fit = [p for p in pairs if p["part"] == "fit"]
check = [p for p in pairs if p["part"] == "check"]
assert not ({{p["project"] for p in fit}} & {{p["project"] for p in check}}), "a project is in both parts"
print(len(pairs), "pairs:", len(fit), "fit,", len(check), "check")
"""

DRIVE = """from google.colab import drive
drive.mount("/content/drive")
import os
OUT = f"/content/drive/MyDrive/{DRIVE_FOLDER}"
os.makedirs(OUT, exist_ok=True)
"""

TRAIN = '''import gc, math, random, statistics, time
import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

assert torch.cuda.is_available(), "Runtime -> Change runtime type -> T4 GPU"
DEVICE = "cuda"
LABELS = ("consistent", "not_enough_evidence", "contradicting")
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def batches(rows, size, shuffle, seed=0):
    order = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), size):
        chunk = [rows[i] for i in order[start:start + size]]
        enc = tokenizer([r["premise"] for r in chunk], [r["hypothesis"] for r in chunk], truncation=True,
                        max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        yield chunk, {k: v.to(DEVICE) for k, v in enc.items()}


def scores(gold, predicted):
    out = {"n": len(gold), "accuracy": round(sum(g == p for g, p in zip(gold, predicted)) / max(len(gold), 1), 4)}
    f1s = {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[label] = round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 4)
    out["macro_f1"] = round(sum(f1s.values()) / len(LABELS), 4)
    out["f1_by_label"] = f1s
    return out


def evaluate(model, rows, to_label):
    model.eval()
    predicted = []
    with torch.no_grad():
        for chunk, enc in batches(rows, 64, shuffle=False):
            predicted += [to_label[i] for i in model(**enc).logits.argmax(-1).tolist()]
    gold = [r["label"] for r in rows]
    result = scores(gold, predicted)
    for key in ("type", "reworded", "lang", "negative"):
        groups = sorted({str(r[key]) for r in rows})
        result[f"accuracy_by_{key}"] = {
            g: f"{sum(gp == pp for gp, pp, r in zip(gold, predicted, rows) if str(r[key]) == g)}/"
               f"{sum(str(r[key]) == g for r in rows)}" for g in groups}
    return result


def train(seed):
    set_seed(seed)
    # fp32: the checkpoint is stored in float16, which transformers keeps by default; fp16 training gives NaN
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, use_safetensors=True,
                                                               dtype=torch.float32).to(DEVICE)
    names = {i: n.lower() for i, n in model.config.id2label.items()}
    nli_to_id = {n: i for i, n in names.items()}
    to_label = {nli_to_id["entailment"]: "consistent", nli_to_id["neutral"]: "not_enough_evidence",
                nli_to_id["contradiction"]: "contradicting"}
    label_id = {v: k for k, v in to_label.items()}
    steps = EPOCHS * math.ceil(len(fit) / BATCH_SIZE)
    decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
    no_decay = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=LEARNING_RATE)
    schedule = get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * steps), steps)
    started = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for chunk, enc in batches(fit, BATCH_SIZE, shuffle=True, seed=seed * 100 + epoch):
            labels = torch.tensor([label_id[r["label"]] for r in chunk], device=DEVICE)
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); schedule.step(); optimizer.zero_grad()
            total += loss.item()
        print(f"seed {seed} epoch {epoch + 1}/{EPOCHS}: mean loss {total / math.ceil(len(fit) / BATCH_SIZE):.4f}")
    result = evaluate(model, check, to_label)
    result["minutes"] = round((time.time() - started) / 60, 1)
    return model, result


per_seed = {}
for seed in SEEDS:
    model, result = train(seed)
    per_seed[str(seed)] = result
    print(f"\\nseed {seed}: check slice accuracy {result['accuracy']}, macro-F1 {result['macro_f1']} ({result['n']} pairs)")
    print(json.dumps({k: v for k, v in result.items() if k not in ("accuracy", "macro_f1", "n")}, indent=1))
    if seed == SAVE_SEED:
        assert next(model.parameters()).dtype == torch.float32
        model.save_pretrained(OUT, safe_serialization=True)
        tokenizer.save_pretrained(OUT)
        print(f"saved the weights of seed {seed} to {OUT}")
    del model
    gc.collect(); torch.cuda.empty_cache()
'''

REPORT = '''def spread(key):
    values = [per_seed[str(s)][key] for s in SEEDS]
    return {"min": min(values), "max": max(values), "mean": round(statistics.mean(values), 4),
            "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0, "by_seed": values}

report = {
    "what": "fine-tuned NLI verifier, nlp/train_nli.ipynb", "model": MODEL, "revision": REVISION,
    "seeds": SEEDS, "saved_seed": SAVE_SEED, "pairs_sha256": PAIRS_SHA256, "fit_pairs": len(fit), "check_pairs": len(check),
    "check_projects": len({p["project"] for p in check}),
    "training": {"epochs": EPOCHS, "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH,
                 "warmup_ratio": WARMUP_RATIO, "weight_decay": WEIGHT_DECAY, "precision": "fp32"},
    "per_seed": per_seed,
    "spread_over_seeds": {"accuracy": spread("accuracy"), "macro_f1": spread("macro_f1")},
    "versions": {"transformers": transformers.__version__, "torch": torch.__version__,
                 "gpu": torch.cuda.get_device_name(0)},
    "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
with open(f"{OUT}/train_report.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, ensure_ascii=False, indent=2)
print(json.dumps(report["spread_over_seeds"], indent=1))
print("\\nDone. Copy", OUT, "to nlp/models/nli-finetuned/ in the repository.")
'''


def build() -> nbformat.NotebookNode:
    if not PAIRS.exists():
        raise SystemExit(f"{PAIRS} not found: run python -m nlp.verify.pairs first")
    t, n = settings()["pairs"]["train"], settings()["verification"]["nli"]
    raw = PAIRS.read_bytes()
    blob = base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")
    values = {"model": n["model"], "revision": n["revision"], "seeds": t["seeds"], "folder": t["drive_folder"]}
    cells = [
        nbformat.v4.new_markdown_cell(INTRO.format(**values)),
        nbformat.v4.new_code_cell(SETUP.format(transformers=t["transformers"])),
        nbformat.v4.new_code_cell(CONSTANTS.format(**values, epochs=t["epochs"], lr=t["learning_rate"],
                                                   batch=t["batch_size"], max_length=t["max_length"],
                                                   warmup=t["warmup_ratio"], decay=t["weight_decay"],
                                                   sha=nli.sha256_of(PAIRS))),
        nbformat.v4.new_code_cell(DATA.format(blob=blob)),
        nbformat.v4.new_code_cell(DRIVE),
        nbformat.v4.new_code_cell(TRAIN),
        nbformat.v4.new_code_cell(REPORT),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                              "kernelspec": {"name": "python3", "display_name": "Python 3"}})
    for k, cell in enumerate(notebook.cells):
        cell["id"] = f"cell-{k}"
    return notebook


def main() -> None:
    notebook = build()
    nbformat.validate(notebook)
    with open(NOTEBOOK, "w", encoding="utf-8", newline="\n") as handle:
        nbformat.write(notebook, handle)
    print(f"wrote {NOTEBOOK} ({NOTEBOOK.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
