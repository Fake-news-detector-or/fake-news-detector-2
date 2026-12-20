"""Our paper-based improvement: cased character n-gram TF-IDF + calibrated Linear SVM.

In the Text Classification lesson, TF-IDF vectors (lower-cased word tokens) feed a linear
classifier.  The 2026 paper (Dell'Oglio et al.) uses the same recipe on ISOT and shows that
capitalisation matters for fake-news detection.  Our single structural change is the feature
view: instead of word tokens we keep the raw case and let TF-IDF extract character n-grams
(3-5 characters).  Everything else (linear SVM, validation-only model selection, one final
test evaluation) stays the same, so the comparison is fair.

The same module trains/evaluates on the project's chronological 70/15/15 splits, saves
`models/improved_svm.joblib`, and is loaded by the Flask app as a fourth model.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.svm import LinearSVC

from src.data import SPLIT_STRATEGY, class_distribution, fingerprint_texts as _fingerprint

MODEL_NAME = "Char TF-IDF (cased) + SVM"
ARTIFACT_NAME = "improved_svm.joblib"
METRICS_NAME = "improved_svm_metrics.json"
SEED = 42
CONFIG = {
    "analyzer": "char_wb",
    "ngram_range": [3, 5],
    "lowercase": False,
    "min_df": 3,
    "max_features": 200000,
    "sublinear_tf": True,
}
# (C, class_weight) candidates; the winner is chosen on validation macro-F1 only.
CANDIDATES = [(c, None) for c in (0.25, 0.5, 1.0, 2.0, 4.0)] + \
             [(c, "balanced") for c in (0.25, 0.5, 1.0, 2.0, 4.0)]


def build_char_encoder():
    """Cased character n-gram TF-IDF: the one change relative to the paper's word TF-IDF."""
    return TfidfVectorizer(
        analyzer=CONFIG["analyzer"],
        ngram_range=tuple(CONFIG["ngram_range"]),
        lowercase=CONFIG["lowercase"],
        min_df=CONFIG["min_df"],
        max_features=CONFIG["max_features"],
        sublinear_tf=CONFIG["sublinear_tf"],
        dtype=np.float32,
    )


def _read_splits(proc_dir):
    splits = {}
    for name in ("train", "val", "test"):
        path = Path(proc_dir) / f"{name}.csv"
        try:
            frame = pd.read_csv(path, usecols=["content_clean", "label"]).fillna("")
        except (OSError, ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not read content_clean and label from {path}: {exc}") from exc
        if frame.empty or frame["content_clean"].astype(str).str.strip().eq("").any():
            raise ValueError(f"{path} must contain non-empty processed article text")
        labels = pd.to_numeric(frame["label"], errors="coerce")
        if labels.isna().any() or not set(labels.unique()) <= {0, 1} or labels.nunique() != 2:
            raise ValueError(f"{path} labels must contain both classes and only 0 and 1")
        frame["content_clean"] = frame["content_clean"].astype(str)
        frame["label"] = labels.astype("int32")
        splits[name] = frame
    return splits


def is_trained_for_splits(model_dir, proc_dir):
    """Whether the saved improved model was evaluated on these exact split texts."""
    model_dir = Path(model_dir)
    if not (model_dir / ARTIFACT_NAME).is_file():
        return False
    try:
        details = json.loads((model_dir / METRICS_NAME).read_text(encoding="utf-8"))
        splits = _read_splits(proc_dir)
    except (OSError, ValueError, KeyError, pd.errors.ParserError, UnicodeDecodeError):
        return False
    fingerprints = {name: _fingerprint(frame["content_clean"].tolist()) for name, frame in splits.items()}
    return details.get("config") == CONFIG and details.get("split_fingerprints") == fingerprints


def _best_threshold(labels, probabilities):
    candidates = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(labels, probabilities >= threshold, average="macro") for threshold in candidates]
    best = max(range(len(candidates)), key=lambda index: (scores[index], -abs(candidates[index] - 0.5)))
    return float(candidates[best])


def _score(labels, probabilities, threshold):
    predictions = probabilities >= threshold
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "threshold": float(threshold),
        "confusion": confusion_matrix(labels, predictions).tolist(),
    }


def _calibrated_probabilities(calibrator, decision_scores):
    scores = np.asarray(decision_scores, dtype=float).reshape(-1, 1)
    return calibrator.predict_proba(scores)[:, 1]


def run(proc_dir, model_dir, results_dir, candidates=None, save=True):
    """Tune on validation, evaluate once on test, then save and update project results."""
    candidates = list(CANDIDATES if candidates is None else candidates)
    splits = _read_splits(proc_dir)
    y_train = splits["train"]["label"].to_numpy()
    y_val = splits["val"]["label"].to_numpy()
    y_test = splits["test"]["label"].to_numpy()

    vec = build_char_encoder()
    X_train = vec.fit_transform(splits["train"]["content_clean"])
    X_val = vec.transform(splits["val"]["content_clean"])
    X_test = vec.transform(splits["test"]["content_clean"])
    print(f"  char TF-IDF shape: {X_train.shape} (train={len(y_train)}, val={len(y_val)}, test={len(y_test)})", flush=True)

    best = None
    for c, class_weight in candidates:
        svc = LinearSVC(C=c, dual="auto", max_iter=10000, random_state=SEED, class_weight=class_weight)
        svc.fit(X_train, y_train)
        calibrator = LogisticRegression(max_iter=1000, random_state=SEED)
        calibrator.fit(svc.decision_function(X_val).reshape(-1, 1), y_val)
        val_probabilities = _calibrated_probabilities(calibrator, svc.decision_function(X_val))
        threshold = _best_threshold(y_val, val_probabilities)
        validation = _score(y_val, val_probabilities, threshold)
        key = (validation["macro_f1"], validation["f1"], validation["balanced_accuracy"], -abs(threshold - 0.5))
        print(f"    C={c:<5} class_weight={str(class_weight):<8} "
              f"val macro-F1={validation['macro_f1']:.4f} acc={validation['accuracy']:.4f} thr={threshold:.2f}", flush=True)
        if best is None or key > best[0]:
            best = (key, c, class_weight, svc, calibrator, threshold, validation)

    _, best_c, best_weight, svc, calibrator, threshold, validation_metrics = best
    test_probabilities = _calibrated_probabilities(calibrator, svc.decision_function(X_test))
    test_metrics = _score(y_test, test_probabilities, threshold)
    train_probabilities = _calibrated_probabilities(calibrator, svc.decision_function(X_train))
    train_metrics = _score(y_train, train_probabilities, threshold)

    details = {
        "model": MODEL_NAME,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": CONFIG,
        "dataset": {name: len(frame) for name, frame in splits.items()},
        "class_distribution": {name: class_distribution(frame["label"].to_numpy()) for name, frame in splits.items()},
        "split_strategy": SPLIT_STRATEGY,
        "split_fingerprints": {name: _fingerprint(frame["content_clean"].tolist()) for name, frame in splits.items()},
        "selected_params": {"C": best_c, "class_weight": best_weight, "threshold": threshold},
        "validation": validation_metrics,
        "train": train_metrics,
        "test": test_metrics,
    }
    print(f"  selected C={best_c} class_weight={best_weight} | "
          f"validation macro-F1={validation_metrics['macro_f1']:.4f} | "
          f"test accuracy={test_metrics['accuracy']:.4f} F1={test_metrics['f1']:.4f} "
          f"macro-F1={test_metrics['macro_f1']:.4f} errors={int(((test_probabilities >= threshold) != y_test).sum())}",
          flush=True)
    if not save:
        return details

    model_dir, results_dir = Path(model_dir), Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "vec": vec,
        "svc": svc,
        "calibrator": calibrator,
        "threshold": threshold,
        "config": CONFIG,
    }, model_dir / ARTIFACT_NAME)
    (model_dir / METRICS_NAME).write_text(json.dumps(details, indent=2), encoding="utf-8")

    metrics_path = model_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metrics = {}
    if not isinstance(metrics, dict):
        metrics = {}
    metrics["dataset"] = details["dataset"]
    metrics["class_distribution"] = details["class_distribution"]
    metrics["split_strategy"] = SPLIT_STRATEGY
    metrics.setdefault("models", {})[MODEL_NAME] = test_metrics
    metrics.setdefault("extra_models", {})[MODEL_NAME] = {
        "selected_params": details["selected_params"],
        "validation": validation_metrics,
        "train": train_metrics,
    }
    metrics_path.write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    results_path = results_dir / "final_results.csv"
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1",
            "roc_auc", "pr_auc", "brier", "mcc")
    row = pd.DataFrame({MODEL_NAME: {key: round(test_metrics[key], 4) for key in keys}}).T
    if results_path.exists():
        previous = pd.read_csv(results_path, index_col=0).drop(index=MODEL_NAME, errors="ignore")
        row = pd.concat([previous, row])
    row.to_csv(results_path)
    return details


def load_for_serving(model_dir):
    """Load the saved improved model, or return None when it has not been trained yet."""
    path = Path(model_dir) / ARTIFACT_NAME
    if not path.is_file():
        return None
    bundle = joblib.load(path)
    required = {"vec", "svc", "calibrator", "threshold", "config"}
    if not isinstance(bundle, dict) or not required <= set(bundle):
        raise ValueError(f"{path} is missing required improved-SVM fields")
    threshold = float(bundle["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Improved-SVM threshold must be between 0 and 1")
    return bundle


def predict(bundle, content):
    """Calibrated fake-news probability for one cleaned article."""
    X = bundle["vec"].transform([content])
    decision = bundle["svc"].decision_function(X)
    return float(_calibrated_probabilities(bundle["calibrator"], decision)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proc-dir", default="data/processed")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    run(args.proc_dir, args.model_dir, args.results_dir)


if __name__ == "__main__":
    main()
