"""Simple, beginner-friendly version of our research-paper experiment.

What this file does (only 4 steps):
  1. Load the cleaned ISOT articles (fake = 1, real = 0).
  2. Make the SAME 60 / 20 / 20 split as the 2026 paper.
  3. Train two models that are identical EXCEPT for one line: the TF-IDF vectorizer.
       Model A (paper baseline): default TF-IDF = lower-cased whole words.
       Model B (our improvement): cased character n-grams (3-5 characters).
     Both use LinearSVC(C=1.0), so the comparison is fair.
  4. Print accuracy, F1 and the number of mistakes on the test split.

Run from the project folder:
    python simple_paper_demo.py

Note: this is the easy-to-read teaching version. The full research replication
(with the paper's exact hyper-parameters, validation tuning, 5 seeds and
significance tests) is in research_paper/paper_replication.py.
"""

from pathlib import Path
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

DATA_DIR = Path(__file__).resolve().parent / "data" / "processed"
SEED = 42


def load_articles():
    """Read the cleaned train/val/test files and join them back into one table."""
    parts = [pd.read_csv(DATA_DIR / f"{name}.csv", usecols=["content_clean", "label"])
             for name in ("train", "val", "test")]
    table = pd.concat(parts, ignore_index=True).fillna("")
    return table["content_clean"].tolist(), table["label"].astype(int).to_numpy()


def paper_split(texts, labels):
    """Stratified 60% train / 20% validation / 20% test (the paper's protocol)."""
    x_train, x_rest, y_train, y_rest = train_test_split(
        texts, labels, test_size=0.40, stratify=labels, random_state=SEED)
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=SEED)
    return x_train, x_val, x_test, y_train, y_val, y_test


def evaluate(name, vectorizer, x_train, y_train, x_val, y_val, x_test, y_test):
    """Train on train, report validation, then evaluate once on test."""
    start = time.time()

    # Step 1: turn text into numbers (fit on training text only!).
    X_train = vectorizer.fit_transform(x_train)
    X_val = vectorizer.transform(x_val)
    X_test = vectorizer.transform(x_test)

    # Step 2: the classifier is the SAME for both models.
    model = LinearSVC(C=1.0, random_state=SEED)
    model.fit(X_train, y_train)

    # Step 3: predictions and scores.
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    result = {
        "name": name,
        "val_f1": f1_score(y_val, val_pred),
        "test_acc": accuracy_score(y_test, test_pred),
        "test_f1": f1_score(y_test, test_pred),
        "errors": int((test_pred != y_test).sum()),
        "seconds": time.time() - start,
    }
    print(f"{name}")
    print(f"  features: {X_train.shape[1]:,} columns | time: {result['seconds']:.0f}s")
    print(f"  validation F1: {result['val_f1']:.4f}")
    print(f"  test accuracy: {result['test_acc']:.4f} | test F1: {result['test_f1']:.4f} "
          f"| errors: {result['errors']} / {len(y_test)}\n")
    return result


def main():
    texts, labels = load_articles()
    x_train, x_val, x_test, y_train, y_val, y_test = paper_split(texts, labels)
    print(f"Total articles: {len(texts):,} | train: {len(x_train):,} | "
          f"validation: {len(x_val):,} | test: {len(x_test):,}\n")

    # Model A: the paper's default TF-IDF (lower-cased word tokens).  <-- baseline
    paper_vectorizer = TfidfVectorizer()

    # Model B: our improvement.  Only the vectorizer changes:
    #   lowercase=False -> keep capital letters (they carry style information)
    #   analyzer="char_wb" + ngram_range=(3, 5) -> learn 3-5 character pieces
    #   min_df=3 and max_features=200_000 -> keep the matrix small enough
    #   sublinear_tf=True -> repeated counts matter less (dampens very long texts)
    improved_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=False,
        min_df=3,
        max_features=200_000,
        sublinear_tf=True,
    )

    baseline = evaluate("A) Paper-style baseline: word TF-IDF (lower-cased) + LinearSVC",
                        paper_vectorizer, x_train, y_train, x_val, y_val, x_test, y_test)
    improved = evaluate("B) Our improvement: cased character TF-IDF + LinearSVC",
                        improved_vectorizer, x_train, y_train, x_val, y_val, x_test, y_test)

    print("Summary")
    print(f"  F1 gain: +{improved['test_f1'] - baseline['test_f1']:.4f}")
    print(f"  Mistakes: {baseline['errors']} -> {improved['errors']} "
          f"(-{baseline['errors'] - improved['errors']} errors)")
    print("  Why it works: keeping capital letters and looking at character pieces")
    print("  preserves writing style (case, punctuation, suffixes, formatting),")
    print("  which is exactly the signal the 2026 paper says ISOT models rely on.")


if __name__ == "__main__":
    main()
