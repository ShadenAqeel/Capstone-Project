"""Metric definitions (project plan, section 8).

Feature 2, extraction:   exact match per field, compared with the regex baseline.
Feature 3, verification: macro-F1 and recall of "contradicting", compared with rules + TF-IDF.
"""
from collections import Counter

from nlp.schema import LABELS, values_equal

IOU_THRESHOLD = 0.5     # a predicted sentence matches a labeled one when their character spans overlap this much


def span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    shared = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = (a_end - a_start) + (b_end - b_start) - shared
    return shared / union if union > 0 else 0.0


def locate(sentence: str, text: str) -> tuple[int, int] | None:
    """Character span of a sentence in its report, or None when it is not a substring."""
    start = text.find(sentence.strip())
    return (start, start + len(sentence.strip())) if start >= 0 else None


def match(predicted_spans: list[tuple[int, int] | None], gold_spans: list[tuple[int, int]],
          threshold: float = IOU_THRESHOLD) -> list[tuple[int, int]]:
    """Pair predicted and gold claims of one report one to one, best overlap first. Returns (pred, gold) indices."""
    candidates = []
    for p, span in enumerate(predicted_spans):
        if span is None:
            continue
        for g, gold in enumerate(gold_spans):
            iou = span_iou(*span, *gold)
            if iou >= threshold:
                candidates.append((iou, p, g))
    used_p, used_g, pairs = set(), set(), []
    for _, p, g in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
        if p not in used_p and g not in used_g:
            used_p.add(p)
            used_g.add(g)
            pairs.append((p, g))
    return pairs


def _ratio(numerator: int, denominator: int):
    return round(numerator / denominator, 4) if denominator else None


def extraction_scores(pairs: list[tuple[dict, dict]], n_predicted: int, n_gold: int) -> dict:
    """pairs holds (predicted claim, gold row) for the matched claims.

    field_accuracy     correct / matched claims
    field_end_to_end   correct / all labeled claims (a missed claim is wrong in every field)
    A value counts only when the type is right too: a number under the wrong type is not the same claim.
    """
    matched = len(pairs)
    spurious, missed = n_predicted - matched, n_gold - matched
    precision, recall = _ratio(matched, n_predicted), _ratio(matched, n_gold)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else (0.0 if n_gold or n_predicted else None)

    def type_ok(p, g):
        return p["type"] == g["claim_type"]

    def value_ok(p, g):
        return type_ok(p, g) and values_equal(g["claim_type"], p["value"], g["claimed_value"])

    def project_ok(p, g):
        return (p["project"] or "") == (g["project_id"] or "")

    correct = {"type": sum(type_ok(p, g) for p, g in pairs), "value": sum(value_ok(p, g) for p, g in pairs),
               "project": sum(project_ok(p, g) for p, g in pairs)}
    everything = sum(type_ok(p, g) and value_ok(p, g) and project_ok(p, g) for p, g in pairs)
    return {
        "n_gold": n_gold, "n_predicted": n_predicted, "matched": matched, "spurious": spurious, "missed": missed,
        "detection": {"precision": precision, "recall": recall, "f1": f1},
        "field_accuracy": {k: _ratio(v, matched) for k, v in correct.items()},
        "field_end_to_end": {k: _ratio(v, n_gold) for k, v in correct.items()},
        "all_fields_correct": {"matched": _ratio(everything, matched), "end_to_end": _ratio(everything, n_gold)},
    }


def verification_scores(predicted: list[str], gold: list[str]) -> dict:
    """Accuracy, per-label precision/recall/F1, macro-F1 over the three labels, recall of "contradicting".

    A predicted label outside the three (for example "missed", when the claim was never extracted)
    is always wrong; it lowers recall of the gold label and belongs to no predicted class.
    """
    if len(predicted) != len(gold):
        raise ValueError("predicted and gold must have the same length")
    per_label, f1s = {}, []
    for label in LABELS:
        tp = sum(p == label and g == label for p, g in zip(predicted, gold, strict=True))
        fp = sum(p == label and g != label for p, g in zip(predicted, gold, strict=True))
        fn = sum(p != label and g == label for p, g in zip(predicted, gold, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "support": tp + fn}
        f1s.append(f1)
    confusion = Counter((g, p) for p, g in zip(predicted, gold, strict=True))
    return {
        "n": len(gold),
        "accuracy": _ratio(sum(p == g for p, g in zip(predicted, gold, strict=True)), len(gold)),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "recall_contradicting": per_label["contradicting"]["recall"],
        "per_label": per_label,
        "confusion_gold_then_predicted": {f"{g} -> {p}": n for (g, p), n in sorted(confusion.items())},
    }
