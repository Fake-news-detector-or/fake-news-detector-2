"""Retrain the live character SVM with subject-held-out ISOT evaluation."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python_project.preprocessing import clean_light


DATA = ROOT / "data" / "ISOT"
MODELS = ROOT / "python_project" / "models"
MODEL_PATH = MODELS / "improved_svm_subject_holdout.joblib"
METRICS_PATH = MODELS / "char_svm_subject_holdout_metrics.json"
TEST_PATH = MODELS / "char_svm_subject_holdout_test.csv.gz"
RANDOM_STATE = 42


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def load_articles() -> tuple[pd.DataFrame, dict[str, int]]:
    frames = []
    for filename, label in (("True.csv", 0), ("Fake.csv", 1)):
        path = DATA / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Extract True.csv and Fake.csv from the ISOT archive first."
            )
        frame = pd.read_csv(path, usecols=["title", "text", "subject"]).dropna(subset=["text"])
        frame["title"] = frame["title"].fillna("").astype(str)
        frame["text"] = frame["text"].astype(str)
        frame["subject"] = frame["subject"].fillna("").astype(str).str.strip()
        frame["label"] = label
        frames.append(frame)

    news = pd.concat(frames, ignore_index=True)
    news["content"] = [
        clean_light(f"{title}. {body}")
        for title, body in zip(news["title"], news["text"])
    ]
    news["content_key"] = news["content"].map(normalize)
    news["title_group"] = news["title"].map(normalize)
    empty_title = news["title_group"].eq("")
    news.loc[empty_title, "title_group"] = news.loc[empty_title, "content_key"].map(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    )
    news = news[news["content_key"].str.len() > 0].copy()

    conflicting = news.groupby("content_key")["label"].nunique()
    conflicting = conflicting[conflicting > 1]
    if not conflicting.empty:
        raise ValueError(
            f"{len(conflicting)} identical normalized articles have conflicting labels."
        )

    original_rows = len(news)
    news = news.drop_duplicates("content_key", keep="first").reset_index(drop=True)
    return news, {"raw_rows": original_rows, "duplicate_rows_removed": original_rows - len(news)}


def grouped_splits(news: pd.DataFrame) -> tuple[np.ndarray, ...]:
    labels = news["label"].to_numpy()
    groups = news["title_group"].to_numpy()
    subjects = news["subject"].str.casefold()
    test_mask = ((labels == 1) & subjects.eq("news")) | (
        (labels == 0) & subjects.eq("worldnews")
    )
    test = np.flatnonzero(test_mask.to_numpy())
    if not len(test) or set(labels[test]) != {0, 1}:
        raise ValueError("The subject-held-out test set must contain both labels.")

    test_groups = set(groups[test])
    train_dev = np.flatnonzero(~test_mask.to_numpy() & ~np.isin(groups, list(test_groups)))
    if not len(train_dev):
        raise ValueError("No training articles remain after holding out subject groups.")

    inner_news = news.iloc[train_dev]
    inner_labels = labels[train_dev]
    inner_groups = groups[train_dev]
    calibration_split = StratifiedGroupKFold(
        n_splits=12, shuffle=True, random_state=RANDOM_STATE + 1
    )
    train_dev_relative, calibration_relative = next(
        calibration_split.split(inner_news["content"], inner_labels, inner_groups)
    )

    train_dev_indices = train_dev[train_dev_relative]
    calibration = train_dev[calibration_relative]
    remaining = news.iloc[train_dev_indices]
    remaining_labels = labels[train_dev_indices]
    remaining_groups = groups[train_dev_indices]
    validation_split = StratifiedGroupKFold(
        n_splits=11, shuffle=True, random_state=RANDOM_STATE + 2
    )
    train_relative, validation_relative = next(
        validation_split.split(remaining["content"], remaining_labels, remaining_groups)
    )
    train = train_dev_indices[train_relative]
    validation = train_dev_indices[validation_relative]

    partitions = {"train": train, "calibration": calibration, "validation": validation, "test": test}
    for (left_name, left), (right_name, right) in combinations(partitions.items(), 2):
        if set(groups[left]).intersection(groups[right]):
            raise AssertionError(f"Title groups overlap between {left_name} and {right_name}.")
    return train, calibration, validation, test


def score_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "articles": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "confusion": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    news, cleaning = load_articles()
    train_idx, calibration_idx, validation_idx, test_idx = grouped_splits(news)
    partitions = {
        "train": train_idx,
        "calibration": calibration_idx,
        "validation": validation_idx,
        "test": test_idx,
    }

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=False,
        min_df=5,
        max_features=120_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    x_train = vectorizer.fit_transform(news.iloc[train_idx]["content"])
    x_calibration = vectorizer.transform(news.iloc[calibration_idx]["content"])
    x_validation = vectorizer.transform(news.iloc[validation_idx]["content"])
    y_train = news.iloc[train_idx]["label"].to_numpy()
    y_calibration = news.iloc[calibration_idx]["label"].to_numpy()
    y_validation = news.iloc[validation_idx]["label"].to_numpy()

    selected = None
    selected_score = -1.0
    validation_runs = []
    for c_value in (0.1, 0.3, 1.0):
        classifier = LinearSVC(
            C=c_value,
            class_weight="balanced",
            max_iter=10_000,
            random_state=RANDOM_STATE,
        )
        classifier.fit(x_train, y_train)
        calibration_scores = classifier.decision_function(x_calibration).reshape(-1, 1)
        calibrator = LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE)
        calibrator.fit(calibration_scores, y_calibration)
        validation_scores = classifier.decision_function(x_validation).reshape(-1, 1)
        validation_probabilities = calibrator.predict_proba(validation_scores)[:, 1]
        validation_result = score_metrics(y_validation, validation_probabilities)
        validation_runs.append(
            {"C": c_value, "macro_f1": validation_result["macro_f1"]}
        )
        if validation_result["macro_f1"] > selected_score:
            selected = (classifier, calibrator, c_value)
            selected_score = validation_result["macro_f1"]

    if selected is None:
        raise RuntimeError("No SVM configuration completed validation.")

    classifier, calibrator, selected_c = selected
    selected_bundle = {
        "vec": vectorizer,
        "svc": classifier,
        "calibrator": calibrator,
        "threshold": 0.5,
        "config": {
            "analyzer": "char_wb",
            "ngram_range": [3, 5],
            "lowercase": False,
            "min_df": 5,
            "max_features": 120_000,
            "C": selected_c,
            "class_weight": "balanced",
            "split_strategy": "subject-held-out-title-groups-v1",
        },
    }

    split_metrics = {}
    for name, indices in partitions.items():
        x = vectorizer.transform(news.iloc[indices]["content"])
        labels = news.iloc[indices]["label"].to_numpy()
        scores = classifier.decision_function(x).reshape(-1, 1)
        probabilities = calibrator.predict_proba(scores)[:, 1]
        split_metrics[name] = score_metrics(labels, probabilities)

    test_content = news.iloc[test_idx]["content"]
    x_lowercase = vectorizer.transform(test_content.str.lower())
    lower_scores = classifier.decision_function(x_lowercase).reshape(-1, 1)
    lower_probabilities = calibrator.predict_proba(lower_scores)[:, 1]
    labels_test = news.iloc[test_idx]["label"].to_numpy()
    lower_metrics = score_metrics(labels_test, lower_probabilities)

    train_text = set(news.iloc[train_idx]["content_key"])
    test_text = set(news.iloc[test_idx]["content_key"])
    metrics = {
        "model": "Character TF-IDF + subject-held-out Linear SVM",
        "split_strategy": "subject-held-out-title-groups-v1",
        "random_state": RANDOM_STATE,
        "test_definition": {
            "held_out_fake_subject": "News",
            "held_out_real_subject": "worldnews",
            "interpretation": "Subject-held-out stress test; subject is a dataset category, not publisher identity.",
        },
        "dataset": {
            "raw_articles": cleaning["raw_rows"],
            "unique_articles": len(news),
            "duplicate_rows_removed": cleaning["duplicate_rows_removed"],
            "splits": {
                name: {
                    "articles": int(len(indices)),
                    "fake": int(news.iloc[indices]["label"].sum()),
                    "fake_ratio": float(news.iloc[indices]["label"].mean()),
                    "title_groups": int(news.iloc[indices]["title_group"].nunique()),
                }
                for name, indices in partitions.items()
            },
        },
        "selected_params": {"C": selected_c, "threshold": 0.5},
        "validation_search": validation_runs,
        "train": split_metrics["train"],
        "validation": split_metrics["validation"],
        "test": split_metrics["test"],
        "lowercase_test": lower_metrics,
        "leakage_checks": {
            "shared_title_groups": 0,
            "shared_normalized_articles": len(train_text.intersection(test_text)),
        },
        "limitations": [
            "ISOT labels are dataset/source labels, not independent fact checks.",
            "The held-out subject categories are dataset topics, not publisher identities, so this is not a publisher-disjoint evaluation.",
            "Results on one ISOT collection do not establish accuracy on current news, unseen publishers, or other languages.",
            "Training scores are in-sample diagnostics; validation selected C; the test set was not used for selection.",
        ],
    }

    if metrics["leakage_checks"]["shared_normalized_articles"] != 0:
        raise AssertionError("Normalized article text overlaps between train and test.")

    joblib.dump(selected_bundle, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    test_articles = news.iloc[test_idx][["content", "label", "subject"]].rename(
        columns={"content": "content_clean"}
    )
    test_articles["split"] = "test"
    test_articles.reset_index(drop=True).to_csv(
        TEST_PATH, index=False, compression="gzip"
    )
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved held-out examples: {TEST_PATH}")
    print("Selected C:", selected_c)
    for name in ("train", "validation", "test", "lowercase_test"):
        result = metrics[name]
        print(
            f"{name}: accuracy={result['accuracy']:.4f}, "
            f"macro_f1={result['macro_f1']:.4f}, errors="
            f"{sum(result['confusion'][i][j] for i in range(2) for j in range(2) if i != j)}"
        )
    print("Splits:", json.dumps(metrics["dataset"]["splits"], sort_keys=True))


if __name__ == "__main__":
    main()
