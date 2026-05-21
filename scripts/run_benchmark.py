"""
experiment_benchmark.py - Research and reproduction benchmark script.

Multi-model benchmark for OOXML internal ZIP member filename-order features.
- Stratified 80/20 hold-out with Accuracy, Precision, Recall, F1, and ROC-AUC.
- Confusion matrices for the best model of each document format.

Related manuscript:
  "E-document Source Identification using Deep Learning: OOXML as an Example"

Training and inference tools are available in scripts/train_model.py and
scripts/predict.py. Outputs are written to results/.
"""
from __future__ import annotations

import ast
import logging
import os
import re
import sys
import warnings

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, MaxAbsScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import xgboost as xgb
except ImportError:
    xgb = None

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.get_logger().setLevel(logging.ERROR)

MAX_LEN = 30
RANDOM_STATE = 42
TEST_SIZE = 0.2
EPOCHS = 10
BATCH_SIZE = 64
RNN_UNITS = 30
DROPOUT = 0.2
EMBED_DIM = 64


def _sparse_to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DATA = os.path.join(REPO_ROOT, "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def _resolve_csv(ds_key: str) -> str:
    variants = {
        "Word": ["Dataset[DOCX_Total].csv", "Dataset[Docx_Total].csv"],
        "PowerPoint": ["Dataset[PPTX_Total].csv", "Dataset[PPT_Total].csv"],
        "Excel": ["Dataset[XLSX_Total].csv", "Dataset[Excel_Total].csv"],
    }
    search_bases = (REPO_DATA, REPO_ROOT)
    for name in variants[ds_key]:
        for base in search_bases:
            p = os.path.join(base, name)
            if os.path.isfile(p):
                return p
    return os.path.join(REPO_DATA, variants[ds_key][0])


DATASETS = {k: _resolve_csv(k) for k in ("Word", "PowerPoint", "Excel")}


# ──────────────────────────────────────────────
# Preprocessing functions (unchanged)
# ──────────────────────────────────────────────

def parse_contents_cell(raw: str) -> List[str]:
    if pd.isna(raw):
        return ["nan"] * MAX_LEN
    s = str(raw).strip()
    try:
        lst = ast.literal_eval(s)
        if not isinstance(lst, list):
            return ["nan"] * MAX_LEN
        return [str(x).strip() for x in lst]
    except (ValueError, SyntaxError):
        return ["nan"] * MAX_LEN


def remove_special_chars(name: str) -> str:
    if name == "nan":
        return "nan"
    return re.sub(r"[^a-z0-9/._-]", "", name.lower())


def remove_numbers(name: str) -> str:
    if name == "nan":
        return "nan"
    return re.sub(r"\d+", "", name)


def dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def paper_preprocess(filename_list: List[str]) -> List[str]:
    cleaned = []
    for fn in filename_list:
        fn = remove_special_chars(fn)
        fn = remove_numbers(fn)
        cleaned.append(fn if fn else "empty")
    cleaned = dedupe_preserve_order(cleaned)
    while len(cleaned) < MAX_LEN:
        cleaned.insert(0, "nan")
    if len(cleaned) > MAX_LEN:
        cleaned = cleaned[-MAX_LEN:]
    return cleaned


def sequences_to_sklearn_text(seqs: List[List[str]]) -> List[str]:
    return [" ".join(f"{i}:{t}" for i, t in enumerate(seq)) for seq in seqs]


def build_tokenizer(seqs_train: List[List[str]]) -> Tuple[dict, int]:
    token_to_idx = {"<pad>": 0, "<unk>": 1}
    next_i = 2
    for seq in seqs_train:
        for t in seq:
            if t not in token_to_idx:
                token_to_idx[t] = next_i
                next_i += 1
    return token_to_idx, next_i


def encode_sequences(seqs: List[List[str]], token_to_idx: dict) -> np.ndarray:
    unk = token_to_idx["<unk>"]
    arr = np.zeros((len(seqs), MAX_LEN), dtype=np.int32)
    for r, seq in enumerate(seqs):
        for c, t in enumerate(seq):
            arr[r, c] = token_to_idx.get(t, unk)
    return arr


# ──────────────────────────────────────────────
# Model building (unchanged)
# ──────────────────────────────────────────────

def make_dl_model(kind: str, vocab_size: int, num_classes: int) -> keras.Model:
    inp = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = layers.Embedding(vocab_size, EMBED_DIM, mask_zero=True)(inp)
    x = layers.Dropout(DROPOUT)(x)
    if kind == "lstm":
        x = layers.LSTM(RNN_UNITS)(x)
    elif kind == "gru":
        x = layers.GRU(RNN_UNITS)(x)
    elif kind == "rnn":
        x = layers.SimpleRNN(RNN_UNITS)(x)
    else:
        raise ValueError(kind)
    x = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ──────────────────────────────────────────────
# Metric computation helper
# ──────────────────────────────────────────────

def compute_metrics(y_test: np.ndarray, y_hat: np.ndarray, y_prob: np.ndarray = None,
                    num_classes: int = None) -> Dict[str, float]:
    """Compute accuracy, macro precision, recall, F1, and ROC-AUC."""
    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_hat)),
        "Precision": float(precision_score(y_test, y_hat, average="macro", zero_division=0)),
        "Recall": float(recall_score(y_test, y_hat, average="macro", zero_division=0)),
        "F1-score": float(f1_score(y_test, y_hat, average="macro", zero_division=0)),
    }
    # ROC-AUC requires probability estimates
    if y_prob is not None and num_classes is not None and num_classes > 2:
        try:
            metrics["ROC-AUC"] = float(roc_auc_score(
                y_test, y_prob, multi_class="ovr", average="macro"
            ))
        except Exception:
            metrics["ROC-AUC"] = float("nan")
    elif y_prob is not None and num_classes == 2:
        try:
            metrics["ROC-AUC"] = float(roc_auc_score(y_test, y_prob[:, 1]))
        except Exception:
            metrics["ROC-AUC"] = float("nan")
    else:
        metrics["ROC-AUC"] = float("nan")
    return metrics


# ──────────────────────────────────────────────
# DL runner (updated to return probabilities)
# ──────────────────────────────────────────────

def run_dl(
    kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    vocab_size: int,
    num_classes: int,
) -> Tuple[Dict[str, float], float, float, np.ndarray]:
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = make_dl_model(kind, vocab_size, num_classes)
    t0 = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        validation_split=0.0,
    )
    train_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    y_prob = model.predict(X_test, verbose=0, batch_size=BATCH_SIZE)
    predict_sec = time.perf_counter() - t1
    y_hat = np.argmax(y_prob, axis=1)
    metrics = compute_metrics(y_test, y_hat, y_prob, num_classes)
    return metrics, train_sec, predict_sec, y_hat


# ──────────────────────────────────────────────
# sklearn model recording (updated for full metrics + probabilities)
# ──────────────────────────────────────────────

def _record(
    results: Dict[str, dict],
    name: str,
    y_test: np.ndarray,
    y_hat: np.ndarray,
    train_sec: float,
    predict_sec: float,
    y_prob: np.ndarray = None,
    num_classes: int = None,
) -> None:
    metrics = compute_metrics(y_test, y_hat, y_prob, num_classes)
    metrics["Train_sec"] = train_sec
    metrics["Predict_sec"] = predict_sec
    metrics["y_hat"] = y_hat
    results[name] = metrics


def sklearn_models(
    X_train_txt: List[str],
    X_test_txt: List[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
) -> Dict[str, dict]:
    results: Dict[str, dict] = {}

    def eval_pipe(name: str, clf, *, binary_vect: bool = False,
                  dense_scale: bool = False, has_proba: bool = True) -> None:
        vect_kw = dict(token_pattern=r"[^\s]+")
        if binary_vect:
            vect_kw["binary"] = True
        steps = [("vect", CountVectorizer(**vect_kw))]
        if dense_scale:
            steps.append(("dense", FunctionTransformer(_sparse_to_dense, accept_sparse=True)))
            steps.append(("scale", MaxAbsScaler()))
        steps.append(("clf", clf))
        pipe = Pipeline(steps)
        t0 = time.perf_counter()
        pipe.fit(X_train_txt, y_train)
        train_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_hat = pipe.predict(X_test_txt)
        predict_sec = time.perf_counter() - t1
        # Get probability estimates if available
        y_prob = None
        if has_proba:
            try:
                y_prob = pipe.predict_proba(X_test_txt)
            except Exception:
                y_prob = None
        _record(results, name, y_test, y_hat, train_sec, predict_sec, y_prob, num_classes)

    # SVM with probability=True for ROC-AUC
    eval_pipe("SVM", SVC(kernel="linear", random_state=RANDOM_STATE, probability=True))
    eval_pipe(
        "Logistic Regression",
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    )
    eval_pipe("Bernoulli Naive Bayes", BernoulliNB(), binary_vect=True)
    eval_pipe(
        "Multi-layer Perceptron",
        MLPClassifier(
            hidden_layer_sizes=(128,),
            max_iter=300,
            random_state=RANDOM_STATE,
            early_stopping=True,
        ),
        dense_scale=True,
    )
    # GradientBoosting (HistGradientBoostingClassifier)
    pipe_gb = Pipeline(
        [
            ("vect", CountVectorizer(token_pattern=r"[^\s]+")),
            ("dense", FunctionTransformer(_sparse_to_dense, accept_sparse=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    pipe_gb.fit(X_train_txt, y_train)
    tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    y_hat_gb = pipe_gb.predict(X_test_txt)
    pr = time.perf_counter() - t1
    try:
        y_prob_gb = pipe_gb.predict_proba(X_test_txt)
    except Exception:
        y_prob_gb = None
    _record(results, "GradientBoosting", y_test, y_hat_gb, tr, pr, y_prob_gb, num_classes)

    eval_pipe("Decision Tree", DecisionTreeClassifier(random_state=RANDOM_STATE))
    eval_pipe(
        "RandomForest",
        RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    )

    if xgb is not None:
        pipe_xgb = Pipeline(
            [
                ("vect", CountVectorizer(token_pattern=r"[^\s]+")),
                (
                    "clf",
                    xgb.XGBClassifier(
                        n_estimators=100,
                        max_depth=6,
                        learning_rate=0.1,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=0,
                    ),
                ),
            ]
        )
        t0 = time.perf_counter()
        pipe_xgb.fit(X_train_txt, y_train)
        tr = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_hat_x = pipe_xgb.predict(X_test_txt)
        pr = time.perf_counter() - t1
        try:
            y_prob_x = pipe_xgb.predict_proba(X_test_txt)
        except Exception:
            y_prob_x = None
        _record(results, "XGBoost", y_test, y_hat_x, tr, pr, y_prob_x, num_classes)

    eval_pipe(
        "KNN",
        KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        dense_scale=True,
    )
    eval_pipe(
        "Extra Trees",
        ExtraTreesClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    )

    # LDA
    svd_pipe = Pipeline(
        [
            ("vect", CountVectorizer(token_pattern=r"[^\s]+", max_features=2000)),
            ("dense", FunctionTransformer(_sparse_to_dense, accept_sparse=True)),
            (
                "lda",
                LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            ),
        ]
    )
    try:
        t0 = time.perf_counter()
        svd_pipe.fit(X_train_txt, y_train)
        tr = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_hat_lda = svd_pipe.predict(X_test_txt)
        pr = time.perf_counter() - t1
        try:
            y_prob_lda = svd_pipe.predict_proba(X_test_txt)
        except Exception:
            y_prob_lda = None
        _record(results, "LDA", y_test, y_hat_lda, tr, pr, y_prob_lda, num_classes)
    except Exception:
        results["LDA"] = {
            "Accuracy": float("nan"), "Precision": float("nan"),
            "Recall": float("nan"), "F1-score": float("nan"),
            "ROC-AUC": float("nan"), "Train_sec": float("nan"),
            "Predict_sec": float("nan"),
        }

    eval_pipe(
        "AdaBoost",
        AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
    )
    return results


def load_and_split(csv_path: str):
    df = pd.read_csv(csv_path)
    if "contents" not in df.columns or "Label" not in df.columns:
        raise ValueError(f"Missing columns: {df.columns.tolist()}")
    raw_lists = [parse_contents_cell(x) for x in df["contents"].values]
    seqs = [paper_preprocess(lst) for lst in raw_lists]
    le = LabelEncoder()
    y = le.fit_transform(df["Label"].astype(str).values)
    idx_train, idx_test = train_test_split(
        np.arange(len(seqs)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    seqs_tr = [seqs[i] for i in idx_train]
    seqs_te = [seqs[i] for i in idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    return seqs_tr, seqs_te, y_train, y_test, le


# ──────────────────────────────────────────────
# Confusion matrix plotting (unchanged)
# ──────────────────────────────────────────────

def plot_confusion_matrices(cm_data: Dict[str, dict], output_dir: str) -> None:
    order = [
        ("Word", "(a) Confusion Matrix - Word"),
        ("PowerPoint", "(b) Confusion Matrix - PowerPoint"),
        ("Excel", "(c) Confusion Matrix - Excel"),
    ]
    available = [(key, title) for key, title in order if key in cm_data]
    n = len(available)
    if n == 0:
        print("No confusion matrix data available.")
        return

    fig, axes = plt.subplots(1, n, figsize=(7 * n + 1, 7))
    if n == 1:
        axes = [axes]

    for ax, (key, base_title) in zip(axes, available):
        d = cm_data[key]
        cm = d["cm"]
        classes = d["classes"]
        acc = d["acc"]
        model_name = d["model"]
        title = f"{base_title} ({model_name})\nAccuracy: {acc:.4f}"

        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes, ax=ax,
            cbar=True, cbar_kws={'shrink': 0.6},
            annot_kws={'size': 8},
        )
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel('Predicted labels', fontsize=9)
        ax.set_ylabel('True labels', fontsize=9)
        ax.tick_params(axis='both', labelsize=7)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        plt.setp(ax.get_yticklabels(), rotation=0)

    plt.tight_layout(pad=2.0)
    png_path = os.path.join(output_dir, "confusion_matrices.png")
    pdf_path = os.path.join(output_dir, "confusion_matrices.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"\nSaved confusion matrices:")
    print(f"  PNG: {png_path}")
    print(f"  PDF: {pdf_path}")


# Best model per document format
BEST_MODELS = {
    "Word": "LSTM",
    "PowerPoint": "GRU",
    "Excel": "GRU",
}


def main():
    all_rows = []
    all_predictions = {}
    all_y_test = {}
    all_labels = {}

    print("=" * 70)
    print("experiment_benchmark.py — Full metrics (Acc, P, R, F1, ROC-AUC) + confusion matrices")
    print("=" * 70)

    for name, path in DATASETS.items():
        if not os.path.isfile(path):
            print(f"[skip] missing file: {path}")
            continue
        print(f"\n{'='*60}")
        print(f"  Dataset: {name}")
        print(f"{'='*60}")

        seqs_tr, seqs_te, y_train, y_test, le = load_and_split(path)
        n_classes = int(y_train.max() + 1)

        # ── Dataset statistics ──
        print(f"  Total samples : {len(y_train) + len(y_test)}")
        print(f"  Train / Test  : {len(y_train)} / {len(y_test)}")
        print(f"  Num editors   : {n_classes}")
        print(f"  Editor labels : {list(le.classes_)}")

        all_y_test[name] = y_test
        all_labels[name] = le.classes_
        all_predictions[name] = {}

        txt_tr = sequences_to_sklearn_text(seqs_tr)
        txt_te = sequences_to_sklearn_text(seqs_te)

        # ── sklearn models ──
        sk = sklearn_models(txt_tr, txt_te, y_train, y_test, n_classes)
        for m, metrics in sk.items():
            row = {
                "Dataset": name,
                "Model": m,
                "Accuracy": metrics["Accuracy"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
                "F1-score": metrics["F1-score"],
                "ROC-AUC": metrics.get("ROC-AUC", float("nan")),
                "Train_sec": metrics["Train_sec"],
                "Predict_sec": metrics["Predict_sec"],
            }
            all_rows.append(row)
            if "y_hat" in metrics:
                all_predictions[name][m] = metrics["y_hat"]
            print(f"  {m:25s}  Acc={metrics['Accuracy']:.4f}  "
                  f"P={metrics['Precision']:.4f}  R={metrics['Recall']:.4f}  "
                  f"F1={metrics['F1-score']:.4f}  AUC={metrics.get('ROC-AUC', float('nan')):.4f}  "
                  f"Train={metrics['Train_sec']:.3f}s")

        # ── DL models ──
        tok, vs = build_tokenizer(seqs_tr)
        vocab_size = vs
        X_train = encode_sequences(seqs_tr, tok)
        X_test = encode_sequences(seqs_te, tok)
        for kind, disp in [("rnn", "RNN"), ("gru", "GRU"), ("lstm", "LSTM")]:
            metrics, tr_sec, pr_sec, y_hat = run_dl(
                kind, X_train, y_train, X_test, y_test, vocab_size, n_classes
            )
            row = {
                "Dataset": name,
                "Model": disp,
                "Accuracy": metrics["Accuracy"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
                "F1-score": metrics["F1-score"],
                "ROC-AUC": metrics.get("ROC-AUC", float("nan")),
                "Train_sec": tr_sec,
                "Predict_sec": pr_sec,
            }
            all_rows.append(row)
            all_predictions[name][disp] = y_hat
            print(f"  {disp:25s}  Acc={metrics['Accuracy']:.4f}  "
                  f"P={metrics['Precision']:.4f}  R={metrics['Recall']:.4f}  "
                  f"F1={metrics['F1-score']:.4f}  AUC={metrics.get('ROC-AUC', float('nan')):.4f}  "
                  f"Train={tr_sec:.3f}s")

    if not all_rows:
        print("\nNo results to report.")
        return

    out = pd.DataFrame(all_rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_dir = RESULTS_DIR

    # ── Save full results CSV ──
    full_csv = os.path.join(output_dir, "benchmark_results_full.csv")
    out.sort_values(["Dataset", "Model"]).to_csv(full_csv, index=False, encoding="utf-8-sig")
    print(f"\nWrote full results: {full_csv}")

    # ── Print pivot tables for each metric ──
    for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Train_sec", "Predict_sec"]:
        pivot = out.pivot(index="Model", columns="Dataset", values=col)
        print(f"\n{'='*60}")
        print(f"  {col} by Model × Dataset")
        print(f"{'='*60}")
        with pd.option_context("display.max_rows", None, "display.width", 120):
            print(pivot.to_string(float_format=lambda x: f"{x:.4f}"))

    # ── Best model detailed report ──
    print(f"\n{'='*60}")
    print("  BEST MODEL — Detailed Classification Report")
    print(f"{'='*60}")
    best_rows = []
    for ds_name, best_model in BEST_MODELS.items():
        if ds_name not in all_predictions or ds_name not in all_y_test:
            continue
        if best_model not in all_predictions[ds_name]:
            print(f"  Warning: {best_model} not found for {ds_name}")
            continue

        y_test = all_y_test[ds_name]
        y_hat = all_predictions[ds_name][best_model]
        classes = all_labels[ds_name]

        # Extract metrics from all_rows
        match = [r for r in all_rows if r["Dataset"] == ds_name and r["Model"] == best_model]
        if match:
            m = match[0]
            best_rows.append({
                "Format": ds_name,
                "Best Model": best_model,
                "Accuracy": m["Accuracy"],
                "Precision": m["Precision"],
                "Recall": m["Recall"],
                "F1-score": m["F1-score"],
                "ROC-AUC": m["ROC-AUC"],
            })

        print(f"\n  --- {ds_name} ({best_model}) ---")
        print(classification_report(y_test, y_hat, target_names=classes, digits=4))

    # ── Best model summary table (for paper) ──
    if best_rows:
        best_df = pd.DataFrame(best_rows)
        best_csv = os.path.join(output_dir, "best_model_metrics.csv")
        best_df.to_csv(best_csv, index=False, encoding="utf-8-sig")
        print(f"\n{'='*60}")
        print("  Best Model Summary (for paper Table)")
        print(f"{'='*60}")
        print(best_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"\n  Saved: {best_csv}")

    # ── Confusion matrices ──
    cm_data = {}
    for ds_name, best_model in BEST_MODELS.items():
        if ds_name not in all_predictions:
            continue
        if best_model not in all_predictions[ds_name]:
            continue
        y_test = all_y_test[ds_name]
        y_hat = all_predictions[ds_name][best_model]
        classes = all_labels[ds_name]
        cm = confusion_matrix(y_test, y_hat)
        acc = float(accuracy_score(y_test, y_hat))
        cm_data[ds_name] = {
            "cm": cm, "classes": classes, "acc": acc, "model": best_model,
        }

    if cm_data:
        plot_confusion_matrices(cm_data, output_dir)


if __name__ == "__main__":
    main()
