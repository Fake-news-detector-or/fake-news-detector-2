import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .preprocessing import preprocess_heavy

def load(folder):
    from tensorflow import keras
    path = folder / "vocab.json"
    settings = json.loads(path.read_text(encoding="utf8"))
    words = settings["vocab"]
    vocabulary = {}
    for index, word in enumerate(words):
        vocabulary[word] = index
    model_path = folder / "lstm_model.keras"
    try:
        model = keras.models.load_model(model_path, compile=False)
    except (ValueError, TypeError) as error:
        if "quantization_config" not in str(error):
            raise
        # Older Keras versions reject this optional, null config field.
        import zipfile
        with zipfile.ZipFile(model_path) as archive:
            config = json.loads(archive.read("config.json"))

        def remove_null_quantization(value):
            if isinstance(value, dict):
                if value.get("quantization_config", 1) is None:
                    value.pop("quantization_config")
                for item in value.values():
                    remove_null_quantization(item)
            elif isinstance(value, list):
                for item in value:
                    remove_null_quantization(item)

        remove_null_quantization(config)
        model = keras.models.model_from_json(json.dumps(config))
        model.load_weights(model_path)
    return model, vocabulary, settings

def predict(bundle, texts):
    model, vocabulary, settings = bundle
    length = settings["max_len"]
    matrix = np.zeros((len(texts), length), dtype="int32")
    for row, text in enumerate(texts):
        words = text.split()[:length]
        for column, word in enumerate(words):
            matrix[row, column] = vocabulary.get(word, 1)

    scores = model.predict(matrix, verbose=0).ravel()
    scores = np.clip(scores.astype(float), 0.000001, 0.999999)
    logits = np.log(scores / (1 - scores))
    temperature = settings.get("temperature", 1.0)
    return 1 / (1 + np.exp(-logits / temperature))



def analyze(bundle, text):
    model, vocabulary, settings = bundle
    words = text.split()[:settings["max_len"]]
    unknown = 0
    for word in words:
        if vocabulary.get(word, 1) == 1:
            unknown += 1
    probability = float(predict(bundle, [text])[0])
    threshold = settings.get("threshold", 0.5)
    return probability, threshold, unknown / max(1, len(words))

def evaluate():
    folder = Path(__file__).parent / "models"
    bundle = load(folder)
    news = pd.read_csv(folder / "news.csv.gz")
    test = news[news["split"] == "test"].sample(100, random_state=42)
    texts = test["content_clean"].apply(preprocess_heavy).tolist()
    scores = predict(bundle, texts)
    threshold = bundle[2].get("threshold", 0.5)
    predictions = (scores >= threshold).astype(int)
    print("LSTM sample of 100 held-out articles")
    print(confusion_matrix(test["label"], predictions))
    print(classification_report(test["label"], predictions, zero_division=0))

if __name__ == "__main__":
    evaluate()
