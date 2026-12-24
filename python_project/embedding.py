"""Bonus based on L. Malarvizhi (2026), JETIR2610090, sections 3.3 and 3.4."""
from pathlib import Path
import pickle
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from .preprocessing import clean_light

def load_baseline(folder):
    with open(folder / "baseline.pkl", "rb") as file:
        return pickle.load(file)

def predict_baseline(bundle, text):
    features = bundle["vec"].transform([text])
    return float(bundle["lr"].predict_proba(features)[0, 1])

def load_sbert(folder):
    from sentence_transformers import SentenceTransformer
    bundle = joblib.load(folder / "sbert_svm.joblib")
    name = bundle["embedding_model"]
    try:
        encoder = SentenceTransformer(name, device="cpu", local_files_only=True)
    except OSError:
        encoder = SentenceTransformer(name, device="cpu")
    encoder.max_seq_length = bundle["max_seq_length"]
    bundle["encoder"] = encoder
    return bundle

def predict_sbert(bundle, text):
    vector = bundle["encoder"].encode([text], normalize_embeddings=True)
    return float(bundle["estimator"].predict_proba(vector)[0, 1])

def predict_improved(bundle, text):
    features = bundle["vec"].transform([text])
    scores = bundle["svc"].decision_function(features)
    probabilities = bundle["calibrator"].predict_proba(scores.reshape(-1, 1))
    return float(probabilities[0, 1])


def style(text):
    words = text.split()
    n = max(len(words), 1)
    upper_words = 0
    capitalised_words = 0
    for word in words:
        if word.isupper():
            upper_words += 1
        if word[0].isupper():
            capitalised_words += 1
    digit_count = 0
    for character in text:
        if character.isdigit():
            digit_count += 1
    return [
        upper_words / n,
        capitalised_words / n,
        text.count("!") / n,
        text.count("?") / n,
        text.count('"') / n,
        digit_count / len(text),
    ]

def bonus(section_demo=False):
    path = Path(__file__).parent / "models/news.csv.gz"
    news = pd.read_csv(path, usecols=["content_clean", "label"]).dropna()
    news["text"] = news.content_clean.str.replace(r"(?i)\breuters\b", "", regex=True)
    news["text"] = news.text.str.replace(r"\s+", " ", regex=True).str.strip().str[:600]
    news = news[news.text.str.len() > 0]
    news = news.drop_duplicates(subset="text")
    sample, _ = train_test_split(news, train_size=10000, stratify=news.label, random_state=42)
    dev, test = train_test_split(sample, test_size=0.20, stratify=sample.label, random_state=42)
    train, val = train_test_split(dev, test_size=0.15, stratify=dev.label, random_state=42)
    print("Train, validation, test", len(train), len(val), len(test))
    print("Fake count", train.label.sum(), val.label.sum(), test.label.sum())

    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                           min_df=2, max_features=30000, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True,
                           min_df=2, max_features=40000, dtype=np.float32)
    if section_demo:
        train_words = word.fit_transform(train.text)
        test_words = word.transform(test.text)
        for classifier in [MultinomialNB(), LogisticRegression(max_iter=1000)]:
            classifier.fit(train_words, train.label)
            predictions = classifier.predict(test_words)
            print(classifier, "Test F1", f1_score(test.label, predictions))
        return

    word.fit(train.text)
    char.fit(train.text)
    scaler = StandardScaler()
    train_styles = []
    for text in train.text:
        train_styles.append(style(text))
    scaler.fit(train_styles)

    def features(data):
        first = word.transform(data.text)
        second = char.transform(data.text)
        base = hstack([first, second], format="csr")
        styles = []
        for text in data.text:
            styles.append(style(text))
        extra = scaler.transform(styles)
        return base, extra

    x, extra = features(train)
    v, extra_val = features(val)
    baseline = LinearSVC(C=1, random_state=42)
    baseline.fit(x, train.label)
    print("Baseline validation macro F1", f1_score(val.label, baseline.predict(v), average="macro"))
    best = -1
    for weight in [0.05, 0.2, 1.0]:
        model = LinearSVC(C=1, random_state=42, max_iter=5000)
        model.fit(hstack([x, weight * extra]), train.label)
        pred = model.predict(hstack([v, weight * extra_val]))
        score = f1_score(val.label, pred, average="macro")
        print("Style weight", weight, "validation macro F1", score)
        if score > best:
            best = score
            chosen = weight
            improved = model

    print("Selected weight", chosen)
    t, extra_test = features(test)
    before = baseline.predict(t)
    after = improved.predict(hstack([t, chosen * extra_test]))
    for name, predictions in [("Baseline", before), ("Style", after)]:
        print(name, "accuracy", accuracy_score(test.label, predictions))
        print(name, "macro F1", f1_score(test.label, predictions, average="macro"))
        print("Errors", (predictions != test.label).sum())
    gain = accuracy_score(test.label, after) - accuracy_score(test.label, before)
    print("Accuracy gain in percentage points", round(100 * gain, 2))
    print("Corrected", ((before != test.label) & (after == test.label)).sum())
    print("New errors", ((before == test.label) & (after != test.label)).sum())

def audit():

    folder = Path(__file__).parent / "models"
    bundle = joblib.load(folder / "improved_svm.joblib")
    data = pd.read_csv(folder / "news.csv.gz")
    train = data[data.split == "train"]
    test = data[data.split == "test"]
    known = set(train.content_clean.str.lower().str.strip())
    overlap = test.content_clean.str.lower().str.strip().isin(known)
    print("Exact train/test matches", overlap.sum())
    print("Test label counts", test.label.value_counts().to_dict())
    articles = test.content_clean.apply(clean_light).str.strip(". ").str.strip()
    for name, texts in [("Original", articles), ("Lowercase", articles.str.lower())]:
        probabilities = []
        for start in range(0, len(texts), 128):
            batch = texts.iloc[start:start + 128]
            features = bundle["vec"].transform(batch)
            scores = bundle["svc"].decision_function(features)
            values = bundle["calibrator"].predict_proba(scores.reshape(-1, 1))
            probabilities.extend(values[:, 1])
        p = np.array(probabilities)
        predicted = p >= bundle["threshold"]
        print(name, "accuracy", accuracy_score(test.label, predicted))
        print("Class score at least 99%", np.sum((p <= 0.01) | (p >= 0.99)))
        print(confusion_matrix(test.label, predicted))

if __name__ == "__main__":
    import sys
    if "--audit" in sys.argv:
        audit()
    else:
        bonus(section_demo="--section" in sys.argv)
