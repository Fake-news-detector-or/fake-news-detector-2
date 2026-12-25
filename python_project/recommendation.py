import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
from .preprocessing import search_text
from .ranked_list import tokenization, cosine_similarity as dict_cosine_similarity

class NewsRecommender:
    def __init__(self, index):
        self.index = index
        self.sessions = {}
        self.document_count = len(index.news)
        self.method = "Article similarity using TF-IDF and cosine similarity"
        self.semantic_warning = None

    def sample_test_article(self, mode="random"):
        pool = self.index.test
        if mode == "balanced":
            label = int(np.random.randint(2))
            pool = pool[pool.label == label]
        sample = pool.sample(1).iloc[0]
        return {"title": "", "text": sample["content_clean"], "id": int(sample.name)}

    def collaborative_scores(self, session, favorites):
        self.sessions[session] = favorites
        if len(self.sessions) > 100:
            self.sessions.pop(next(iter(self.sessions)))
        history = list(self.sessions.values())
        article_set = set()
        for row in history:
            for i in row:
                article_set.add(i)
        articles = sorted(article_set)
        scores = np.zeros(self.document_count)
        if not favorites or len(history) < 2:
            return scores

        rating_rows = []
        for row in history:
            row_values = []
            for i in articles:
                if i in row:
                    row_values.append(1)
                else:
                    row_values.append(0)
            rating_rows.append(row_values)
        ratings = np.array(rating_rows)
        selected = []
        for i in favorites:
            selected.append(articles.index(i))
        similarity = sklearn_cosine_similarity(ratings.T[selected], ratings.T)
        scores[articles] = similarity.mean(axis=0)
        scores[favorites] = 0
        return scores

    def recommend(self, title, text, favorites, session):
        content = (title + " " + text).strip()
        summary = search_text(content[:600])
        query_words = tokenization(summary)
        score_map = self.index.cosine_scores(query_words, self.index.all_documents)
        scores = np.array(
            [score_map.get(document_id, 0.0) for document_id in self.index.all_documents],
            dtype=float,
        )
        method = self.method
        collaborative = self.collaborative_scores(session, favorites)
        if favorites:
            similarities = np.zeros(self.document_count, dtype=float)
            for favorite_id in favorites:
                favorite_vector = self.index.matrix[favorite_id]
                similarities += np.fromiter(
                    (
                        dict_cosine_similarity(favorite_vector, document_vector)
                        for document_vector in self.index.matrix
                    ),
                    dtype=float,
                    count=self.document_count,
                )
            similarities /= len(favorites)
            scores = 0.6 * scores + 0.4 * similarities
            scores[favorites] = 0
            method = "60% current article + 40% saved articles"

        if collaborative.max() > 0:
            scores = 0.5 * scores + 0.5 * collaborative
            method = "50% article preferences + 50% item-based collaborative filtering"

        results = []
        for index in scores.argsort()[::-1]:
            if scores[index] <= 0 or len(results) == 5:
                break
            article = self.index.news.iloc[index]["content_clean"]
            if article.strip() == content or search_text(article[:600]) == summary:
                continue
            item = self.index.item(index, scores[index])
            item["rank"] = len(results) + 1
            item["semantic_similarity"] = None
            results.append(item)
        return {"results": results, "method": method}
