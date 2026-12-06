"""Fine-tune the NLI verifier on this machine: the training of nlp/train_nli.ipynb, run locally.

    caffeinate -i .venv/bin/python -m nlp.verify.train_local

Same code (nlp/verify/nli_train.py, which the notebook copies unchanged), same pairs file and hash, revision,
seeds, hyperparameters (make_notebook.hyperparameters, from settings.yaml), fp32, first seed saved.

Device: Apple MPS if it works, otherwise CPU.
1. Before training, one batch of check pairs is scored on MPS and on CPU with the untouched checkpoint. If the
   logits differ by more than LOGIT_TOLERANCE, or the predicted labels differ, training runs on CPU.
2. If a loss is not finite in the first EARLY_STEPS steps on MPS, or MPS runs out of memory, the run restarts
   on CPU.
3. After EARLY_STEPS steps the total time is estimated; over MAX_HOURS the run stops and says so.
The report records which device was used and why. --cpu-because "<reason>" skips MPS and records the reason
(used when MPS passed the check but did not train, e.g. memory swapping). Progress goes to nlp/cache/train_nli.log.

Weights, tokenizer and train_report.json go to verification.nli.finetuned_path (nlp/models/nli-finetuned/,
git-ignored); train_report.json is also copied to nlp/results/step4_train_report.json.
"""
import gc
import json
import platform
import shutil
import subprocess
import sys
import time

import torch

from nlp.settings import NLP_ROOT
from nlp.verify import nli, nli_train
from nlp.verify.make_notebook import hyperparameters
from nlp.verify.pairs import PAIRS

LOG = NLP_ROOT / "cache" / "train_nli.log"
REPORT_COPY = NLP_ROOT / "results" / "step4_train_report.json"
LOGIT_TOLERANCE = 1e-3
EARLY_STEPS = 50
MAX_HOURS = 3.0


def log(message: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def chip() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or platform.processor()
    except (OSError, subprocess.SubprocessError):
        return platform.processor()


def mps_check(hp: dict, rows: list[dict]) -> dict:
    """Score the same batch on MPS and on CPU with the untouched checkpoint; compare the logits."""
    if not torch.backends.mps.is_available():
        return {"mps_available": False, "use_mps": False, "why": "MPS is not available"}
    tokenizer = nli_train.load_tokenizer(hp)
    logits = {}
    for device in ("cpu", "mps"):
        nli_train.set_seed(0)
        model = nli_train.load_model(hp, device).eval()
        _, enc = next(nli_train.batches(tokenizer, rows[:16], 16, hp["max_length"], device))
        with torch.no_grad():
            logits[device] = model(**enc).logits.float().cpu()
        del model, enc
    del tokenizer
    gc.collect()
    torch.mps.empty_cache()                   # free the check's MPS memory before training
    diff = (logits["cpu"] - logits["mps"]).abs().max().item()
    same = bool((logits["cpu"].argmax(-1) == logits["mps"].argmax(-1)).all())
    use = diff <= LOGIT_TOLERANCE and same
    return {"mps_available": True, "max_abs_logit_difference": round(diff, 8), "same_labels": same,
            "tolerance": LOGIT_TOLERANCE, "use_mps": use,
            "why": "MPS matches CPU on one batch" if use else "MPS logits differ from CPU beyond the tolerance"}


class Watch:
    """on_step for nli_train: progress, a finite loss in the first steps, and the time estimate."""

    def __init__(self, device: str, total_steps: int):
        self.device, self.total, self.done, self.started = device, total_steps, 0, None

    def __call__(self, step: int, loss: float) -> None:
        if self.started is None:
            self.started = time.time()
        self.done += 1
        if self.done <= EARLY_STEPS and not (loss == loss and abs(loss) != float("inf")):
            raise nli_train.StopTraining(f"nonfinite: loss {loss} at step {self.done} on {self.device}")
        if self.done == EARLY_STEPS:
            per_step = (time.time() - self.started) / (EARLY_STEPS - 1)
            hours = per_step * self.total / 3600
            log(f"estimate after {EARLY_STEPS} steps on {self.device}: {per_step:.2f} s per step, "
                f"{self.total} steps in all, about {hours * 60:.0f} minutes of training")
            if hours > MAX_HOURS:
                raise nli_train.StopTraining(f"too long: about {hours:.1f} hours on {self.device}, "
                                             f"over the limit of {MAX_HOURS} hours")
        if self.done % 25 == 0:
            log(f"step {self.done}/{self.total} loss {loss:.4f}")


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    overwrite = "--overwrite" in args
    forced = args[args.index("--cpu-because") + 1] if "--cpu-because" in args else None
    out = nli.finetuned_dir()
    if (out / "model.safetensors").exists() and not overwrite:
        log(f"{out} already holds weights; pass --overwrite to train again")
        return 1
    hp = hyperparameters()
    with open(PAIRS, encoding="utf-8") as handle:
        pairs = [json.loads(line) for line in handle if line.strip()]
    sha = nli.sha256_of(PAIRS)
    check = [p for p in pairs if p["part"] == "check"]
    fit = [p for p in pairs if p["part"] == "fit"]
    log(f"pairs {len(pairs)} ({len(fit)} fit, {len(check)} check), sha256 {sha[:16]}, seeds {hp['seeds']}")

    if forced:
        device_check = {"use_mps": False, "why": f"CPU chosen by hand: {forced}"}
    else:
        device_check = mps_check(hp, check)
    log(f"device check: {json.dumps(device_check)}")
    device = "mps" if device_check["use_mps"] else "cpu"
    total = len(hp["seeds"]) * nli_train.steps_per_seed(fit, hp)
    where = {"trained_on": "this Mac, with nlp/verify/train_local.py (not Google Colab)", "chip": chip(),
             "machine": platform.machine(), "macos": platform.mac_ver()[0], "python": platform.python_version(),
             "device_check": device_check}
    while True:
        try:
            report = nli_train.run_all(pairs, hp, str(out), device, sha, where, log, Watch(device, total))
            break
        except nli_train.StopTraining as stop:
            if str(stop).startswith("nonfinite") and device == "mps":
                log(f"{stop}; restarting on CPU")
                where["fallback"] = f"MPS gave a loss that is not finite ({stop}); trained on CPU instead"
                shutil.rmtree(out, ignore_errors=True)
                device = "cpu"
                continue
            log(f"STOPPED: {stop}. Nothing was saved as final weights.")
            shutil.rmtree(out, ignore_errors=True)
            return 2
        except RuntimeError as error:
            if device == "mps" and "out of memory" in str(error):
                log(f"MPS out of memory ({str(error)[:160]}); restarting on CPU")
                where["fallback"] = f"MPS ran out of memory ({str(error)[:160]}); trained on CPU instead"
                shutil.rmtree(out, ignore_errors=True)
                gc.collect()
                torch.mps.empty_cache()
                device = "cpu"
                continue
            raise
    REPORT_COPY.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"done on {device}. Spread over seeds: {json.dumps(report['spread_over_seeds'])}")
    log(f"weights of seed {report['saved_seed']} in {out}; report copied to {REPORT_COPY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
