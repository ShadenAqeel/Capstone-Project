"""
train_intake.py - Feature 1 (Member 1): train and evaluate the intake layer.

    python train_intake.py download [N] # download N training PDFs (default 100) into .cache/pdf_train
    python train_intake.py classifier   # fine-tune ResNet18: table vs text regions  -> models/region_resnet18.pt
    python train_intake.py ocr [N]      # OCR N page images, compare with the true text -> results/ocr_eval.csv

Labels are free: the PDFs' text layer tells us where the tables are (pymupdf find_tables) and where the
text blocks are, so we can cut labelled crops without labelling by hand.
Train crops come from 100 PDFs of TRAIN-split projects; test crops come from the 8 held-out documents
used in data/page_images (other projects), including blurred and low-resolution copies.
"""

import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import requests
from PIL import Image, ImageFilter

from intake import LABELS, ocr_lines, readability, to_square

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
DPI = 100
random.seed(0)


# ----------------------------------------------------------------------------
# Training PDFs: latest report of train-split projects, half from the newer layout, half from older ones
# ----------------------------------------------------------------------------
def download_train_pdfs(n=100):
    reports = pd.read_csv(ROOT / "data" / "reports.csv", parse_dates=["report_date"])
    held_out = set(pd.read_csv(ROOT / "data" / "page_images" / "index.csv").project_id)
    pool = (reports[reports.pdf_url.notna() & (reports.split == "train") & ~reports.project_id.isin(held_out)]
            .sort_values("report_date").groupby("project_id").tail(1))
    new, old = pool[pool.report_date >= "2024-03-01"], pool[pool.report_date < "2024-03-01"]
    chosen = pd.concat([new.head(n // 2), old.sample(min(len(old), n - min(len(new), n // 2)), random_state=1)])
    folder = ROOT / ".cache" / "pdf_train"
    folder.mkdir(parents=True, exist_ok=True)
    for row in chosen.itertuples():
        path = folder / f"{row.doc_id}.pdf"
        if not path.exists():
            path.write_bytes(requests.get(row.pdf_url, timeout=120).content)
    print(f"{len(list(folder.glob('*.pdf')))} training PDFs in {folder}")


# ----------------------------------------------------------------------------
# Labelled crops from PDFs
# ----------------------------------------------------------------------------
def overlaps(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def crops_from_pdf(path, max_pages=6):
    """Yield (crop image, label) for tables and text blocks on the first pages of a PDF."""
    scale = DPI / 72
    for page in list(pymupdf.open(path))[:max_pages]:
        pix = page.get_pixmap(dpi=DPI)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        tables = [t.bbox for t in page.find_tables().tables]
        for bbox in tables:
            if (bbox[2] - bbox[0]) > 100 and (bbox[3] - bbox[1]) > 30:
                yield img.crop([int(v * scale) for v in bbox]), "table"
        for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
            box = (x0, y0, x1, y1)
            if (x1 - x0) > 150 and (y1 - y0) > 15 and len(text) > 40 and not any(overlaps(box, t) for t in tables):
                yield img.crop([int(v * scale) for v in box]), "text"


def degrade(img, strong=False):
    """Random scan-like damage so the model also works on bad image pages.
    strong=True (test set): always blur or lower the resolution, never leave the crop clean."""
    r = random.random() * (0.66 if strong else 1)
    if r < 0.33:
        return img.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 1.5)))
    if r < 0.66:
        small = img.resize((max(1, img.width // 3), max(1, img.height // 3)))
        return small.resize(img.size)
    return img


def build_set(pdfs, degrade_all=False):
    xs, ys = [], []
    for pdf in pdfs:
        for crop, label in crops_from_pdf(pdf):
            square = to_square(crop)  # damage is applied at model size, or resizing would erase it
            xs.append(degrade(square, strong=True) if degrade_all else square)
            ys.append(LABELS.index(label))
    return xs, np.array(ys)


# ----------------------------------------------------------------------------
# Training: ResNet18 pretrained on ImageNet, last block + new head fine-tuned (transfer learning)
# ----------------------------------------------------------------------------
def train_classifier(epochs=3):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18
    from torchvision.transforms.functional import normalize, to_tensor
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    train_pdfs = sorted((ROOT / ".cache" / "pdf_train").glob("*.pdf"))
    test_pdfs = sorted((ROOT / ".cache" / "pdf").glob("*.pdf"))
    x_train, y_train = build_set(train_pdfs)
    x_test, y_test = build_set(test_pdfs)
    x_test_bad, y_test_bad = build_set(test_pdfs, degrade_all=True)
    print(f"train crops {len(x_train)} {np.bincount(y_train)} | test crops {len(x_test)} {np.bincount(y_test)}")

    def tensor(imgs, augment=False):
        return torch.stack([normalize(to_tensor(degrade(i) if augment else i),
                                      [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) for i in imgs])

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    optimizer = torch.optim.Adam([{"params": model.layer4.parameters(), "lr": 1e-4},
                                  {"params": model.fc.parameters(), "lr": 1e-3}])
    weights = torch.tensor(len(y_train) / (len(LABELS) * np.bincount(y_train)), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(len(x_train))
        total = 0.0
        for start in range(0, len(order), 32):
            idx = order[start:start + 32]
            xb = tensor([x_train[i] for i in idx], augment=True)
            yb = torch.tensor(y_train[idx])
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}: loss {total / len(order):.3f}")

    def predict(imgs):
        model.eval()
        with torch.no_grad():
            return np.concatenate([model(tensor(imgs[i:i + 64])).argmax(1).numpy()
                                   for i in range(0, len(imgs), 64)])

    # classic baseline: logistic regression on 32x32 grey pixels
    def pixels(imgs):
        return np.stack([np.asarray(i.convert("L").resize((32, 32)), dtype=np.float32).ravel() / 255 for i in imgs])
    baseline = LogisticRegression(max_iter=2000, class_weight="balanced").fit(pixels(x_train), y_train)

    results = {"train_crops": int(len(y_train)), "test_crops": int(len(y_test)),
               "test_class_counts": dict(zip(LABELS, np.bincount(y_test).tolist()))}
    for name, (xt, yt) in {"clean": (x_test, y_test), "degraded": (x_test_bad, y_test_bad)}.items():
        pred, base = predict(xt), baseline.predict(pixels(xt))
        results[name] = {
            "resnet18_accuracy": round(accuracy_score(yt, pred), 3),
            "resnet18_macro_f1": round(f1_score(yt, pred, average="macro"), 3),
            "baseline_logreg_accuracy": round(accuracy_score(yt, base), 3),
            "baseline_logreg_macro_f1": round(f1_score(yt, base, average="macro"), 3),
            "majority_class_accuracy": round(float(np.bincount(yt).max() / len(yt)), 3),
        }
        print(name, classification_report(yt, pred, target_names=LABELS, digits=3))

    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models" / "region_resnet18.pt")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "classifier_eval.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


# ----------------------------------------------------------------------------
# OCR evaluation: are the same numbers recovered from the image copy as from the text page?
# ----------------------------------------------------------------------------
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text):
    return [n.replace(",", "") for n in NUMBER.findall(text) if len(n.replace(",", "")) >= 2]


def evaluate_ocr(n_pages):
    index = pd.read_csv(ROOT / "data" / "page_images" / "index.csv")
    docs = index.doc_id.unique()[:max(1, n_pages // 4)]
    sample = index[index.doc_id.isin(docs)].head(n_pages)
    # resumable: pages already scored in results/ocr_eval.csv are kept and skipped
    saved = RESULTS / "ocr_eval.csv"
    rows = pd.read_csv(saved).to_dict("records") if saved.exists() else []
    done = {r["image_file"] for r in rows}
    for row in sample.itertuples():
        if row.image_file in done:
            continue
        image = Image.open(ROOT / "data" / "page_images" / row.image_file)
        start = time.time()
        ocr_text = "\n".join(l["text"] for l in ocr_lines(image))
        truth = numbers(row.true_text)
        found = set(numbers(ocr_text))
        recall = sum(n in found for n in truth) / len(truth) if truth else None
        rows.append({"image_file": row.image_file, "variant": row.variant,
                     "readability_check": readability(""),  # an image page has no text layer
                     "numbers_in_true_text": len(truth),
                     "number_recall_ocr": round(recall, 3) if recall is not None else None,
                     "number_recall_text_layer_only": 0.0,   # baseline: no text layer on an image page
                     "seconds": round(time.time() - start)})
        print(rows[-1])
        RESULTS.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(RESULTS / "ocr_eval.csv", index=False)


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "classifier"
    if task == "download":
        download_train_pdfs(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    elif task == "classifier":
        train_classifier()
    elif task == "ocr":
        evaluate_ocr(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
