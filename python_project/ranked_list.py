import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .preprocessing import search_text

class NewsIndex:
    def __init__(self, folder):
        self.news = pd.read_csv(folder / "news.csv.gz")
        grouped_test = folder / "char_svm_subject_holdout_test.csv.gz"
        self.test = (
            pd.read_csv(grouped_test)
            if grouped_test.is_file()
            else self.news[self.news["split"] == "test"]
        )
        summaries = self.news["content_clean"].str[:600].apply(search_text)
        self.vectorizer = TfidfVectorizer(sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(summaries)
        self.columns = self.matrix.tocsc()

    def documents(self, term):
        column = self.vectorizer.vocabulary_.get(term)
        if column is None:
            return set()
        return set(self.columns.getcol(column).indices)

    def search(self, query, method="cosine"):
        parts = re.split(r"\s+(AND|OR|NOT)\s+", query.strip())
        matches = set()
        positive = []
        operation = "OR"
        for part in parts:
            if part in ("AND", "OR", "NOT"):
                operation = part
                continue
            for term in search_text(part).split():
                docs = self.documents(term)
                if operation == "NOT":
                    matches -= docs
                elif operation == "AND":
                    matches &= docs
                else:
                    matches |= docs
                if operation != "NOT":
                    positive.append(term)

        vector = self.vectorizer.transform([" ".join(positive)])
        if method == "jaccard":
            query_terms = set()
            for term in positive:
                query_terms.add(self.vectorizer.vocabulary_.get(term, term))
            scores = {}
            for i in matches:
                start, end = self.matrix.indptr[i:i + 2]
                terms = set(self.matrix.indices[start:end])
                scores[i] = len(terms & query_terms) / len(terms | query_terms)
        else:
            scores = cosine_similarity(vector, self.matrix)[0]
        ranked = sorted(matches, key=lambda i: (-scores[i], i))
        results = []
        for i in ranked[:5]:
            results.append(self.item(i, scores[i]))
        return results

    def item(self, index, score):
        article = self.news.iloc[index]
        if article["label"] == 1:
            label = "fake"
        else:
            label = "real"
        return {
            "id": int(index),
            "similarity": float(score),
            "label": label,
            "snippet": article["content_clean"][:320]
        }
