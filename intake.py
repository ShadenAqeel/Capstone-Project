"""
intake.py - Feature 1 (Member 1): read a status report, even pages that were exported as images.

    from intake import read_document
    pages = read_document("report.pdf")   # also accepts .png / .jpg / .txt
    # -> [{"page": 1, "text": "...", "method": "text" | "ocr", "regions": [...]}, ...]

For every page:
  1. Readability check: does the page have a usable text layer?  (no -> it is an image or garbled)
  2. Text pages are read directly. Image/garbled pages are rendered and read with OCR (EasyOCR, Arabic + English).
  3. Regions: on OCR pages, the OCR lines are grouped into blocks and each block is classified as
     "table" or "text" by a ResNet18 fine-tuned on our reports (transfer learning, see train_intake.py).
     Table blocks are what Member 2 reads numbers from.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

MODEL_PATH = Path(__file__).parent / "models" / "region_resnet18.pt"
LABELS = ["table", "text"]
OCR_DPI = 150
MIN_CHARS = 40          # fewer characters than this = no usable text layer
MIN_CLEAN_RATIO = 0.85  # share of "normal" characters below this = garbled text layer


# ----------------------------------------------------------------------------
# 1. Readability check
# ----------------------------------------------------------------------------
_NORMAL = re.compile(r"[A-Za-z0-9؀-ۿ\s.,;:%$()\-/'\"&+#*[\]|]")


def readability(text):
    """'text' if the text layer is usable, otherwise 'image' (no text) or 'garbled'."""
    stripped = text.strip()
    if len(stripped) < MIN_CHARS:
        return "image"
    clean_ratio = len(_NORMAL.findall(stripped)) / len(stripped)
    if "(cid:" in stripped or clean_ratio < MIN_CLEAN_RATIO:
        return "garbled"
    return "text"


# ----------------------------------------------------------------------------
# 2. OCR
# ----------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _ocr_reader(langs):
    import easyocr  # imported lazily: loading the models takes a few seconds
    return easyocr.Reader(list(langs), gpu=False, verbose=False)


def ocr_words(image):
    """OCR with the English model first; if confidence is low, retry with Arabic + English."""
    pixels = np.array(image.convert("RGB"))
    best = None
    for langs in (("en",), ("ar", "en")):
        results = _ocr_reader(langs).readtext(pixels)
        conf = np.mean([r[2] for r in results]) if results else 0.0
        if best is None or conf > best[1]:
            best = (results, conf)
        if conf >= 0.6:  # good enough: the page is in English
            break
    return best[0]


def ocr_lines(image):
    """OCR an image -> list of lines [{"text", "box": (x0, y0, x1, y1)}], top to bottom."""
    words = []
    for box, text, _conf in ocr_words(image):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        words.append({"text": text, "box": (min(xs), min(ys), max(xs), max(ys))})
    words.sort(key=lambda w: (w["box"][1] + w["box"][3]) / 2)

    lines = []  # words whose vertical centres are close belong to the same line
    for w in words:
        centre = (w["box"][1] + w["box"][3]) / 2
        if lines and abs(centre - lines[-1]["centre"]) < 0.6 * (w["box"][3] - w["box"][1]):
            lines[-1]["words"].append(w)
        else:
            lines.append({"centre": centre, "words": [w]})
    out = []
    for line in lines:
        ws = sorted(line["words"], key=lambda w: w["box"][0])
        boxes = [w["box"] for w in ws]
        out.append({"text": "  ".join(w["text"] for w in ws),
                    "box": (min(b[0] for b in boxes), min(b[1] for b in boxes),
                            max(b[2] for b in boxes), max(b[3] for b in boxes))})
    return out


def group_blocks(lines, max_gap=25):
    """Group consecutive OCR lines into blocks separated by vertical gaps."""
    blocks = []
    for line in lines:
        if blocks and line["box"][1] - blocks[-1]["box"][3] < max_gap:
            b = blocks[-1]
            b["lines"].append(line["text"])
            b["box"] = (min(b["box"][0], line["box"][0]), b["box"][1],
                        max(b["box"][2], line["box"][2]), max(b["box"][3], line["box"][3]))
        else:
            blocks.append({"lines": [line["text"]], "box": line["box"]})
    return blocks


# ----------------------------------------------------------------------------
# 3. Region classifier (ResNet18, fine-tuned in train_intake.py)
# ----------------------------------------------------------------------------
def to_square(img, size=224):
    """Pad a crop to a white square (keeps the aspect ratio) and resize it."""
    img = img.convert("RGB")
    side = max(img.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas.resize((size, size))


@lru_cache(maxsize=1)
def _classifier():
    import torch
    from torchvision.models import resnet18
    model = resnet18()
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    return model.eval()


def classify_region(crop):
    """Return ("table" | "text", probability)."""
    import torch
    from torchvision.transforms.functional import normalize, to_tensor
    x = normalize(to_tensor(to_square(crop)), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    with torch.no_grad():
        probs = torch.softmax(_classifier()(x.unsqueeze(0)), dim=1)[0]
    i = int(probs.argmax())
    return LABELS[i], round(float(probs[i]), 3)


# ----------------------------------------------------------------------------
# read_document: the function the app calls
# ----------------------------------------------------------------------------
def read_image_page(image, page_no, classify=True):
    lines = ocr_lines(image)
    regions = []
    for block in group_blocks(lines):
        x0, y0, x1, y1 = (int(v) for v in block["box"])
        if classify and MODEL_PATH.exists() and (y1 - y0) > 20 and (x1 - x0) > 40:
            label, prob = classify_region(image.crop((x0, y0, x1, y1)))
        else:
            label, prob = None, None
        regions.append({"box": (x0, y0, x1, y1), "label": label, "prob": prob,
                        "text": "\n".join(block["lines"])})
    return {"page": page_no, "text": "\n".join(l["text"] for l in lines), "method": "ocr",
            "regions": regions}


def read_document(path, classify=True):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [{"page": 1, "text": path.read_text(encoding="utf-8"), "method": "text", "regions": []}]
    if suffix in (".png", ".jpg", ".jpeg"):
        return [read_image_page(Image.open(path), 1, classify)]

    pages = []
    for page in pymupdf.open(path):
        text = page.get_text()
        if readability(text) == "text":
            pages.append({"page": page.number + 1, "text": text, "method": "text", "regions": []})
        else:
            pix = page.get_pixmap(dpi=OCR_DPI)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append(read_image_page(image, page.number + 1, classify))
    return pages
