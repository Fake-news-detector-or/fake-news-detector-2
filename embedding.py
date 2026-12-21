"""ISOT experiment adapted from Dell'Oglio et al. (2026), doi:10.1016/j.ins.2026.123407."""
from pathlib import Path
import pickle
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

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

def experiment():
    news = pd.read_csv(Path(__file__).parent / "models/news.csv.gz")
    train, rest = train_test_split(
        news, test_size=0.4, stratify=news["label"], random_state=42
    )
    validation, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=42
    )
    word = TfidfVectorizer()
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=False,
        min_df=3,
        max_features=200000,
        sublinear_tf=True
    )
    for name, vectorizer in [("Word", word), ("Character", char)]:
        x_train = vectorizer.fit_transform(train["content_clean"])
        if name == "Word":
            x_test = vectorizer.transform(test["content_clean"])
            for classifier in [MultinomialNB(), LogisticRegression(max_iter=1000)]:
                classifier.fit(x_train, train["label"])
                predictions = classifier.predict(x_test)
                print(classifier, "Test F1", f1_score(test["label"], predictions))
        model = LinearSVC(C=1.0, random_state=42)
        model.fit(x_train, train["label"])
        for split, data in [("Validation", validation), ("Test", test)]:
            features = vectorizer.transform(data["content_clean"])
            predictions = model.predict(features)
            score = f1_score(data["label"], predictions)
            print(name, split, "F1", round(score, 4))

if __name__ == "__main__":
    experiment()
