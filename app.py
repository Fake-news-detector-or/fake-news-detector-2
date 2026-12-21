import os
import json
from pathlib import Path
import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import embedding
import rnn
import lstm
from preprocessing import clean_light, preprocess_heavy
from ranked_list import NewsIndex
from recommendation import NewsRecommender
from chatbot import ProjectChatbot, MAX_MESSAGE_CHARS

ROOT = Path(__file__).resolve().parent
BASE_NAME = "TF-IDF + Logistic Regression"
LSTM_NAME = "LSTM"
SBERT_NAME = "SBERT + SVM"
IMPROVED_NAME = "Char TF-IDF (cased) + SVM"

class Predictor:
    def __init__(self, folder):
        self.metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        self.loaded = {}
        self.translator = rnn.load_translator(folder)
        self.errors = []
        loaders = {
            BASE_NAME: embedding.load_baseline,
            "BiRNN": rnn.load,
            LSTM_NAME: lstm.load,
            IMPROVED_NAME: lambda path: joblib.load(path / "improved_svm.joblib"),
            SBERT_NAME: embedding.load_sbert
        }
        for name, load in loaders.items():
            try:
                self.loaded[name] = load(folder)
            except Exception as error:
                self.errors.append(f"{name} - {error}")

        if BASE_NAME in self.loaded:
            self.base = self.loaded[BASE_NAME]
            self.names = self.base["vec"].get_feature_names_out()
        self.improved_svm = self.loaded.get(IMPROVED_NAME)

    def _top_words(self, proc, k=6):
        X = self.base["vec"].transform([proc]).tocsr()
        contrib = X.data * self.base["lr"].coef_[0][X.indices]
        word_positions = np.array([
            index for index, feature in enumerate(self.names[X.indices])
            if not str(feature).startswith("char__")
        ])
        order = word_positions[np.argsort(contrib[word_positions])] if len(word_positions) else np.array([], dtype=int)

        def word(position):
            feature = str(self.names[X.indices[position]])
            if feature.startswith("word__"):
                feature = feature[len("word__"):]
            return [feature, round(float(contrib[position]), 3)]

        return ([word(j) for j in order[::-1][:k] if contrib[j] > 0],
                [word(j) for j in order[:k] if contrib[j] < 0])

    def _improved_top_words(self, content, k=6):
        """Character n-grams that pushed the cased char TF-IDF + SVM toward each class."""
        bundle = self.improved_svm
        X = bundle["vec"].transform([content]).tocsr()
        coef = np.asarray(bundle["svc"].coef_).ravel()
        names = bundle["vec"].get_feature_names_out()
        if X.nnz == 0:
            return [], []
        columns = X.indices
        contrib = X.data * coef[columns]
        order = np.argsort(contrib)

        def shown(position):
            feature = str(names[columns[position]]).replace(" ", "␣")
            return [feature, round(float(contrib[position]), 3)]

        return ([shown(j) for j in order[::-1][:k] if contrib[j] > 0],
                [shown(j) for j in order[:k] if contrib[j] < 0])


    def predict(self, title, text):
        content = (clean_light(title) + ". " + clean_light(text)).strip(". ")
        processed = preprocess_heavy(content)
        tokens = processed.split()
        if len(tokens) < 5:
            raise ValueError("Please paste a few English sentences.")

        results = {}
        details = {"unknown_rate": 0}
        for name, bundle in self.loaded.items():
            threshold = 0.5
            if name == LSTM_NAME:
                probability, threshold, unknown = lstm.analyze(bundle, processed)
                details["unknown_rate"] = unknown
            elif name == "BiRNN":
                probability = rnn.predict(bundle, processed)
            elif name == BASE_NAME:
                probability = embedding.predict_baseline(bundle, content)
                threshold = bundle.get("threshold", 0.5)
                details["top_fake"], details["top_real"] = self._top_words(content)
            elif name == IMPROVED_NAME:
                probability = embedding.predict_improved(bundle, content)
                threshold = bundle["threshold"]
                fake, real = self._improved_top_words(content)
                details["improved_top_fake"] = fake
                details["improved_top_real"] = real
            else:
                probability = embedding.predict_sbert(bundle, content)
                threshold = bundle["threshold"]

            results[name] = {
                "label": "fake" if probability >= threshold else "real",
                "p_fake": probability,
                "threshold": float(threshold)
            }

        scores = self.metrics["extra_models"]
        def validation_score(name):
            return scores.get(name, {}).get("validation", {}).get("macro_f1", -1)

        primary = max(results, key=validation_score)
        labels = {row["label"] for row in results.values()}
        phrase = "likely " + results[primary]["label"] + " news"
        agreement = "models agree" if len(labels) == 1 else "models disagree"
        translation, weights = self.translator.translate(phrase)
        agreement_ar, _ = self.translator.translate(agreement)
        return dict(
            attention=weights,
            translated_words=translation.split(),
            phrase=phrase,
            translation=translation + " · " + agreement_ar,
            agreement=agreement,
            **details,
            models=results,
            primary=primary,
            label=results[primary]["label"],
            p_fake=results[primary]["p_fake"],
            p_real=1 - results[primary]["p_fake"],
            agree=len(labels) == 1,
            words=len(content.split()),
            original=(title + " " + text).strip().split(),
            cleaned=tokens[:300],
            tokens=len(tokens),
            truncated=len(tokens) > 300
        )

def create_app(model_dir):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 1000000
    pred = Predictor(model_dir)
    assistant = ProjectChatbot(pred.metrics["models"])
    index_data = NewsIndex(model_dir)
    recommender = NewsRecommender(index_data)
    recommendation_error = None

    @app.get("/")
    def index():
        return send_from_directory(ROOT, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify(model_loaded=bool(pred.loaded), lstm=LSTM_NAME in pred.loaded, baseline=BASE_NAME in pred.loaded,
                       improved_svm=IMPROVED_NAME in pred.loaded, sbert_svm=SBERT_NAME in pred.loaded,
                       demo=bool(pred.metrics and pred.metrics.get("demo")), errors=pred.errors,
                       chatbot=True, birnn="BiRNN" in pred.loaded,
                       recommendations_available=recommender is not None,
                       recommendation_documents=recommender.document_count if recommender else 0,
                       recommendation_error=recommendation_error,
                       recommendation_method=recommender.method if recommender else None,
                       recommendation_warning=recommender.semantic_warning if recommender else None)

    @app.get("/api/metrics")
    def metrics():
        return (jsonify(pred.metrics), 200) if pred.metrics else (jsonify(error="No metrics yet."), 404)

    @app.get("/api/sample")
    def sample():
        if recommender is None:
            return jsonify(error=f"Test samples are unavailable: {recommendation_error}"), 503
        return jsonify(recommender.sample_test_article())

    @app.post("/api/predict")
    def predict():
        if not bool(pred.loaded):
            return jsonify(error="No trained model found. Run: python app.py"), 503
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        text = str(d.get("text", "")).strip()
        if not text:
            return jsonify(error="Paste the article text first."), 400
        try:
            return jsonify(pred.predict(str(d.get("title", ""))[:500], text[:50000]))
        except ValueError as e:
            return jsonify(error=str(e)), 400

    @app.get("/api/search")
    def search():
        query = request.args.get("q", "")[:150]
        method = request.args.get("method", "cosine")
        return jsonify(index_data.search(query, method))

    @app.post("/api/recommendations")
    def recommendations():
        if recommender is None:
            return jsonify(error=f"News recommendations are unavailable: {recommendation_error}"), 503
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        title = str(d.get("title", ""))[:500]
        text = str(d.get("text", ""))[:50000]
        if not title.strip() and not text.strip():
            return jsonify(error="Enter a headline or article text first."), 400
        try:
            saved = d.get("favorites", [])
            if not isinstance(saved, list):
                saved = []
            ids = [i for i in saved if type(i) is int and 0 <= i < len(index_data.news)]
            session = str(d.get("session", "local"))[:64]
            return jsonify(recommender.recommend(title, text, ids[-10:], session))
        except ValueError as e:
            return jsonify(error=str(e)), 400

    @app.post("/api/chat")
    def chat():
        """Project chat assistant: rules + FAQ retrieval + session frame + page context."""
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        raw_message = d.get("message")
        if not isinstance(raw_message, str) or not raw_message.strip():
            return jsonify(error="Type a question first."), 400
        message = raw_message.strip()
        if len(message) > MAX_MESSAGE_CHARS:
            return jsonify(error=f"Message is too long (max {MAX_MESSAGE_CHARS} characters)."), 400
        return jsonify(assistant.reply(message, context=d.get("context"), state=d.get("state")))

    return app


if __name__ == "__main__":
    app = create_app(ROOT / "models")
    port = int(os.environ.get("NEWS_PORT", "5097"))
    if os.environ.get("NEWS_BROWSER") == "1":
        import threading
        import webbrowser
        threading.Timer(1, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    app.run(host="127.0.0.1", port=port)
