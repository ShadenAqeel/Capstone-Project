# Member 3 - feature 4: risk prediction
# Question: will the project's rating (PDO or IP) drop in the next status report?
#
#   python risk.py train       train the models and save the best one
#   python risk.py P167946     risk for one project (uses its last report)
#
# Models:
#   baseline 1: logistic regression (numbers)
#   baseline 2: gradient boosting (numbers)
#   MLP on the numbers only
#   MLP on the numbers + text of key_issues (pretrained embeddings = transfer learning)
# Train on split=train, choose on split=val, test once on split=test.
# If sentence-transformers is not installed, the text uses TF-IDF + SVD instead.

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data"
MODELS = Path(__file__).parent / "models"
RESULTS = Path(__file__).parent / "results"
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEED = 42

NUM_COLS = ["pdo_curr_score", "ip_curr_score", "risk_curr_score",
            "pdo_change", "ip_change", "risk_change",
            "time_elapsed_pct", "pct_disbursed", "disb_gap",
            "closing_extended_days", "was_extended",
            "log_financing", "risk_missing", "has_text"]

# Arabic names for the top factors
NAMES_AR = {
    "pdo_curr_score": "تقييم التقدم نحو الهدف (PDO)",
    "ip_curr_score": "تقييم تقدم التنفيذ (IP)",
    "risk_curr_score": "تقييم الخطر العام",
    "pdo_change": "تغير تقييم PDO عن التقرير السابق",
    "ip_change": "تغير تقييم IP عن التقرير السابق",
    "risk_change": "تغير تقييم الخطر عن التقرير السابق",
    "time_elapsed_pct": "نسبة الوقت المنقضي",
    "pct_disbursed": "نسبة الصرف",
    "disb_gap": "الفجوة بين الوقت المنقضي ونسبة الصرف",
    "closing_extended_days": "أيام تمديد الإغلاق",
    "was_extended": "تم تمديد الإغلاق",
    "log_financing": "حجم التمويل",
    "risk_missing": "لا يوجد تقييم خطر",
    "has_text": "وجود نص القضايا الرئيسية",
    "text": "نص التقرير (القضايا الرئيسية)",
}


# ---------- 1. data ----------

def add_features(df):
    df = df.copy()
    df["pdo_change"] = df["pdo_curr_score"] - df["pdo_prev_score"]
    df["ip_change"] = df["ip_curr_score"] - df["ip_prev_score"]
    df["risk_change"] = df["risk_curr_score"] - df["risk_prev_score"]
    df["disb_gap"] = df["time_elapsed_pct"] - df["pct_disbursed"]  # positive = spending is behind time
    df["was_extended"] = (df["closing_extended_days"].fillna(0) > 0).astype(int)
    df["log_financing"] = np.log1p(df["financing_m"])
    df["risk_missing"] = df["risk_curr_score"].isna().astype(int)
    df["key_issues"] = df["key_issues"].fillna("")
    df["has_text"] = (df["key_issues"].str.len() > 0).astype(int)
    return df


def load_reports():
    df = pd.read_csv(DATA / "reports.csv")
    score_cols = ["pdo_prev_score", "pdo_curr_score", "ip_prev_score", "ip_curr_score",
                  "risk_prev_score", "risk_curr_score"]
    for col in score_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return add_features(df)


# ---------- 2. text ----------

st_model = None  # the pretrained model, loaded once


def load_st_model():
    global st_model
    if st_model is None:
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(EMB_MODEL)
    return st_model


def fit_text_encoder(train_texts):
    # try the pretrained embeddings first, if not installed use TF-IDF + SVD (fit on train only)
    try:
        load_st_model()
        return {"method": f"embeddings ({EMB_MODEL})", "tfidf": None, "svd": None}
    except Exception:
        tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
        X = tfidf.fit_transform(train_texts)
        svd = TruncatedSVD(n_components=64, random_state=SEED)
        svd.fit(X)
        return {"method": "tfidf+svd (fallback: sentence-transformers not installed)", "tfidf": tfidf, "svd": svd}


def encode_texts(encoder, texts):
    texts = list(texts)
    if encoder["tfidf"] is None:
        vectors = load_st_model().encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    else:
        vectors = encoder["svd"].transform(encoder["tfidf"].transform(texts))
    vectors = np.asarray(vectors, dtype=float)
    # a report with no text gets a zero vector (has_text tells the model)
    for i in range(len(texts)):
        if texts[i].strip() == "":
            vectors[i] = 0.0
    return vectors


# ---------- 3. models ----------

def make_models():
    models = {}
    models["logistic_regression"] = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000))
    models["gradient_boosting"] = HistGradientBoostingClassifier(
        class_weight="balanced", max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)
    models["mlp_numbers"] = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 16), alpha=1e-2, max_iter=500,
                      early_stopping=True, random_state=SEED))
    models["mlp_numbers_text"] = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 16), alpha=1e-2, max_iter=500,
                      early_stopping=True, random_state=SEED))
    return models


def oversample(X, y):
    # MLP has no class_weight, so we repeat the small class rows (train only)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng(SEED)
    extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
    idx = np.concatenate([neg, pos, extra])
    return X[idx], y[idx]


def best_threshold(y, proba):
    # the threshold with the best F1 on val, then used as it is on test
    best_t = 0.5
    best_f1 = -1
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t = t
            best_f1 = f1
    return float(best_t)


def bootstrap_auc(y, proba, n=2000):
    # 95% interval for the test AUC: resample the test rows many times
    rng = np.random.default_rng(SEED)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], proba[idx]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def train():
    df = load_reports()
    df = df[df["rating_dropped_next"].notna()]
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    y_train = train_df["rating_dropped_next"].astype(int).to_numpy()
    y_val = val_df["rating_dropped_next"].astype(int).to_numpy()
    y_test = test_df["rating_dropped_next"].astype(int).to_numpy()

    # numbers only
    X_train = train_df[NUM_COLS].to_numpy(dtype=float)
    X_val = val_df[NUM_COLS].to_numpy(dtype=float)
    X_test = test_df[NUM_COLS].to_numpy(dtype=float)

    # numbers + text
    encoder = fit_text_encoder(train_df["key_issues"])
    Xt_train = np.hstack([X_train, encode_texts(encoder, train_df["key_issues"])])
    Xt_val = np.hstack([X_val, encode_texts(encoder, val_df["key_issues"])])
    Xt_test = np.hstack([X_test, encode_texts(encoder, test_df["key_issues"])])

    results = {
        "rows": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "positives": {"train": int(y_train.sum()), "val": int(y_val.sum()), "test": int(y_test.sum())},
        "text_method": encoder["method"],
        "models": {},
    }
    fitted = {}

    for name, model in make_models().items():
        if name == "mlp_numbers_text":
            Xtr, Xv, Xte = Xt_train, Xt_val, Xt_test
        else:
            Xtr, Xv, Xte = X_train, X_val, X_test

        if name.startswith("mlp"):
            Xb, yb = oversample(Xtr, y_train)
            model.fit(Xb, yb)
        else:
            model.fit(Xtr, y_train)

        p_val = model.predict_proba(Xv)[:, 1]
        p_test = model.predict_proba(Xte)[:, 1]
        t = best_threshold(y_val, p_val)

        val_auc = roc_auc_score(y_val, p_val)
        test_auc = roc_auc_score(y_test, p_test)
        test_f1 = f1_score(y_test, (p_test >= t).astype(int), zero_division=0)
        results["models"][name] = {
            "val_auc": float(val_auc),
            "threshold_from_val": t,
            "test_auc": float(test_auc),
            "test_auc_ci95": bootstrap_auc(y_test, p_test),
            "test_f1": float(test_f1),
            "test_f1_at_0.5": float(f1_score(y_test, (p_test >= 0.5).astype(int), zero_division=0)),
        }
        fitted[name] = (model, t)
        print(f"{name:20s} val AUC {val_auc:.3f} | test AUC {test_auc:.3f} | test F1 {test_f1:.3f}")

    # choose the model with the best val AUC (we do not use test to choose)
    chosen = None
    for name in results["models"]:
        if chosen is None or results["models"][name]["val_auc"] > results["models"][chosen]["val_auc"]:
            chosen = name
    results["chosen_by_val_auc"] = chosen
    print("chosen (best val AUC):", chosen, "| text:", encoder["method"])

    # save the chosen model and the results
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    model, t = fitted[chosen]
    medians = train_df[NUM_COLS].median().to_dict()
    saved = {"name": chosen, "model": model, "threshold": t, "encoder": encoder, "medians": medians}
    joblib.dump(saved, MODELS / "risk_model.joblib")
    with open(RESULTS / "risk_eval.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


# ---------- 4. predict ----------

saved_model = None  # loaded once


def load_model():
    global saved_model
    if saved_model is None:
        path = MODELS / "risk_model.joblib"
        try:
            saved_model = joblib.load(path)
        except Exception:
            # no model yet, or a file from an old version of this code
            print("training the risk model first (python risk.py train)")
            train()
            saved_model = joblib.load(path)
    return saved_model


def latest_report(project):
    df = load_reports()
    rows = df[df["project_id"] == project].sort_values("report_date")
    if len(rows) == 0:
        raise ValueError(f"no status report for project {project}")
    return rows.iloc[-1]


def model_input(row, saved):
    X = row[NUM_COLS].to_numpy(dtype=float).reshape(1, -1)
    if saved["name"] == "mlp_numbers_text":
        X = np.hstack([X, encode_texts(saved["encoder"], [row["key_issues"]])])
    return X


def probability(row, saved):
    return float(saved["model"].predict_proba(model_input(row, saved))[0, 1])


def predict_risk(project, changes=None):
    """-> {probability, top_factors, ...}. changes = {column: new value} (used by what_if)."""
    saved = load_model()
    row = latest_report(project).copy()
    if changes:
        for col, value in changes.items():
            row[col] = value
        row = add_features(pd.DataFrame([row])).iloc[0]  # recompute the features after the change
    prob = probability(row, saved)

    # top factors: set one feature to the typical (median) value and see how much the risk goes down
    effects = []
    for col in NUM_COLS:
        if pd.isna(row[col]) or row[col] == saved["medians"][col]:
            continue
        row2 = row.copy()
        row2[col] = saved["medians"][col]
        effects.append((col, prob - probability(row2, saved)))
    if saved["name"] == "mlp_numbers_text" and row["key_issues"]:
        row2 = row.copy()
        row2["key_issues"] = ""
        row2["has_text"] = 0
        effects.append(("text", prob - probability(row2, saved)))
    effects.sort(key=lambda e: -e[1])

    top = []
    for col, effect in effects[:3]:
        if effect <= 0:
            continue
        value = None
        if col != "text" and not pd.isna(row[col]):
            value = round(float(row[col]), 2)
        top.append({"factor": col, "factor_ar": NAMES_AR[col], "value": value, "raises_risk_by": round(effect, 3)})

    return {"project": project, "report_date": row["report_date"], "probability": round(prob, 3),
            "high_risk": prob >= saved["threshold"], "threshold": round(saved["threshold"], 2),
            "model": saved["name"], "top_factors": top}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    else:
        project = sys.argv[1] if len(sys.argv) > 1 else "P167946"
        print(json.dumps(predict_risk(project), indent=2, ensure_ascii=False, default=str))
