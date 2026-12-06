"""The fine-tuning code of the NLI verifier: one source for both routes.

- nlp/verify/train_local.py imports it and trains on this machine (Apple MPS or CPU).
- nlp/verify/make_notebook.py copies this file, unchanged, into a cell of nlp/train_nli.ipynb (Colab, CUDA).
  nlp/tests/test_pairs.py checks that the cell is this file, so the two routes cannot drift.

It imports nothing from nlp/, so it runs in a notebook as it is. hp is a dict with model, revision, seeds,
epochs, learning_rate, batch_size, max_length, warmup_ratio, weight_decay. Every model is loaded in fp32: the
checkpoint is stored in float16, which transformers keeps by default, and fp16 training gives NaN. The weights of
the first seed, fixed in advance, are the ones saved, whatever the scores.
"""
import gc
import math
import random
import statistics
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = ("consistent", "not_enough_evidence", "contradicting")


class StopTraining(RuntimeError):
    """Raised by an on_step callback to stop the run (a loss that is not finite, a run that would take too long)."""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_tokenizer(hp: dict):
    return AutoTokenizer.from_pretrained(hp["model"], revision=hp["revision"])


def load_model(hp: dict, device: str):
    model = AutoModelForSequenceClassification.from_pretrained(hp["model"], revision=hp["revision"],
                                                               use_safetensors=True, dtype=torch.float32)
    return model.to(device)


def label_maps(model) -> tuple[dict, dict]:
    """(model output index -> our label, our label -> index), read from the checkpoint's id2label."""
    names = {int(i): n.lower() for i, n in model.config.id2label.items()}
    index = {n: i for i, n in names.items()}
    to_label = {index["entailment"]: "consistent", index["neutral"]: "not_enough_evidence",
                index["contradiction"]: "contradicting"}
    return to_label, {v: k for k, v in to_label.items()}


def batches(tokenizer, rows: list[dict], size: int, max_length: int, device: str, shuffle: bool = False, seed: int = 0):
    order = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), size):
        chunk = [rows[i] for i in order[start:start + size]]
        enc = tokenizer([r["premise"] for r in chunk], [r["hypothesis"] for r in chunk], truncation=True,
                        max_length=max_length, padding=True, return_tensors="pt")
        yield chunk, {k: v.to(device) for k, v in enc.items()}


def scores(gold: list[str], predicted: list[str]) -> dict:
    out = {"n": len(gold), "accuracy": round(sum(g == p for g, p in zip(gold, predicted, strict=True)) / max(len(gold), 1), 4)}
    f1s = {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[label] = round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 4)
    out["macro_f1"] = round(sum(f1s.values()) / len(LABELS), 4)
    out["f1_by_label"] = f1s
    return out


def evaluate(model, tokenizer, rows: list[dict], hp: dict, device: str) -> dict:
    to_label, _ = label_maps(model)
    model.eval()
    predicted = []
    with torch.no_grad():
        for _, enc in batches(tokenizer, rows, 64, hp["max_length"], device):
            predicted += [to_label[i] for i in model(**enc).logits.argmax(-1).tolist()]
    gold = [r["label"] for r in rows]
    result = scores(gold, predicted)
    for key in ("type", "reworded", "lang", "negative"):
        groups = sorted({str(r[key]) for r in rows})
        result[f"accuracy_by_{key}"] = {
            g: f"{sum(gp == pp for gp, pp, r in zip(gold, predicted, rows, strict=True) if str(r[key]) == g)}/"
               f"{sum(str(r[key]) == g for r in rows)}" for g in groups}
    return result


def steps_per_seed(fit: list[dict], hp: dict) -> int:
    return hp["epochs"] * math.ceil(len(fit) / hp["batch_size"])


def train_one(seed: int, fit: list[dict], check: list[dict], tokenizer, hp: dict, device: str,
              log=print, on_step=None):
    """(model, scores on the check slice). on_step(step, loss) is called after every optimizer step."""
    set_seed(seed)
    model = load_model(hp, device)
    _, label_id = label_maps(model)
    steps = steps_per_seed(fit, hp)
    decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
    no_decay = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": hp["weight_decay"]},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=hp["learning_rate"])
    schedule = get_linear_schedule_with_warmup(optimizer, int(hp["warmup_ratio"] * steps), steps)
    started, step = time.time(), 0
    for epoch in range(hp["epochs"]):
        model.train()
        total = 0.0
        for chunk, enc in batches(tokenizer, fit, hp["batch_size"], hp["max_length"], device, shuffle=True,
                                  seed=seed * 100 + epoch):
            labels = torch.tensor([label_id[r["label"]] for r in chunk], device=device)
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            value = loss.item()
            total += value
            if on_step is not None:
                on_step(step, value)
        log(f"seed {seed} epoch {epoch + 1}/{hp['epochs']}: mean loss {total / math.ceil(len(fit) / hp['batch_size']):.4f}")
    result = evaluate(model, tokenizer, check, hp, device)
    result["minutes"] = round((time.time() - started) / 60, 1)
    return model, result


def spread(per_seed: dict, seeds: list[int], key: str) -> dict:
    values = [per_seed[str(s)][key] for s in seeds]
    return {"min": min(values), "max": max(values), "mean": round(statistics.mean(values), 4),
            "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0, "by_seed": values}


def run_all(pairs: list[dict], hp: dict, out_dir: str, device: str, pairs_sha256: str, where: dict,
            log=print, on_step=None) -> dict:
    """Train one model per seed, score each on the check slice, save the FIRST seed's weights and tokenizer to
    out_dir, and return train_report (also written to out_dir/train_report.json). where describes the machine."""
    import json
    import os

    fit = [p for p in pairs if p["part"] == "fit"]
    check = [p for p in pairs if p["part"] == "check"]
    if {p["project"] for p in fit} & {p["project"] for p in check}:
        raise ValueError("a project is in both parts")
    seeds, save_seed = list(hp["seeds"]), hp["seeds"][0]
    tokenizer = load_tokenizer(hp)
    os.makedirs(out_dir, exist_ok=True)
    per_seed = {}
    for seed in seeds:
        model, result = train_one(seed, fit, check, tokenizer, hp, device, log, on_step)
        per_seed[str(seed)] = result
        log(f"seed {seed}: check slice accuracy {result['accuracy']}, macro-F1 {result['macro_f1']} "
            f"({result['n']} pairs, {result['minutes']} min)")
        log(json.dumps({k: v for k, v in result.items() if k not in ("accuracy", "macro_f1", "n")}, indent=1))
        if seed == save_seed:
            assert next(model.parameters()).dtype == torch.float32
            model.save_pretrained(out_dir, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)
            log(f"saved the weights of seed {seed} to {out_dir}")
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()
    import transformers

    report = {
        "what": "fine-tuned NLI verifier (nlp/verify/nli_train.py)", "model": hp["model"], "revision": hp["revision"],
        "seeds": seeds, "saved_seed": save_seed, "pairs_sha256": pairs_sha256, "fit_pairs": len(fit),
        "check_pairs": len(check), "check_projects": len({p["project"] for p in check}),
        "training": {k: hp[k] for k in ("epochs", "learning_rate", "batch_size", "max_length", "warmup_ratio",
                                        "weight_decay")} | {"precision": "fp32"},
        "per_seed": per_seed,
        "spread_over_seeds": {"accuracy": spread(per_seed, seeds, "accuracy"),
                              "macro_f1": spread(per_seed, seeds, "macro_f1")},
        "where": {**where, "device": device, "transformers": transformers.__version__, "torch": torch.__version__},
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "train_report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report
