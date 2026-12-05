"""Write nlp/train_nli.ipynb, the Colab notebook that fine-tunes the NLI model on nlp/verify/pairs.jsonl.

    python -m nlp.verify.make_notebook

The notebook is self-contained: the pairs are embedded (gzip + base64) and checked by SHA-256, the model and
revision, the seeds and the training values come from nlp/config/settings.yaml (pairs.train, verification.nli).
The training code is nlp/verify/nli_train.py, copied into one cell unchanged; nlp/verify/train_local.py runs the
same file on this machine. One "Run all" on a T4: it trains one model per seed, prints each seed's validation scores on the check slice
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
TRAINING_CODE = NLP_ROOT / "verify" / "nli_train.py"     # copied unchanged into one cell: one source for both routes


def hyperparameters() -> dict:
    """What nli_train needs, from settings.yaml: the same dict for the notebook and nlp/verify/train_local.py."""
    t, n = settings()["pairs"]["train"], settings()["verification"]["nli"]
    return {"model": n["model"], "revision": n["revision"], "seeds": list(t["seeds"]), "epochs": t["epochs"],
            "learning_rate": t["learning_rate"], "batch_size": t["batch_size"], "max_length": t["max_length"],
            "warmup_ratio": t["warmup_ratio"], "weight_decay": t["weight_decay"]}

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

CONSTANTS = """HP = {hp!r}
SEEDS = HP["seeds"]
SAVE_SEED = SEEDS[0]          # fixed in advance: the weights of this seed are the ones saved (run_all)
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

RUN = """import json, torch
assert torch.cuda.is_available(), "Runtime -> Change runtime type -> T4 GPU"
where = {"trained_on": "Google Colab", "chip": torch.cuda.get_device_name(0)}
report = run_all(pairs, HP, OUT, "cuda", PAIRS_SHA256, where)
print(json.dumps(report["spread_over_seeds"], indent=1))
print("Done. Copy", OUT, "to nlp/models/nli-finetuned/ in the repository.")
"""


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
        nbformat.v4.new_code_cell(CONSTANTS.format(hp=hyperparameters(), folder=t["drive_folder"],
                                                   sha=nli.sha256_of(PAIRS))),
        nbformat.v4.new_code_cell(DATA.format(blob=blob)),
        nbformat.v4.new_code_cell(DRIVE),
        nbformat.v4.new_code_cell(TRAINING_CODE.read_text(encoding="utf-8")),
        nbformat.v4.new_code_cell(RUN),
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
