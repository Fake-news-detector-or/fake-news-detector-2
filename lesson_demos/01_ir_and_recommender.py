"""NLP2 lesson demo 1 — Information Retrieval + Recommender Systems.

Covers these course topics in one small, readable file:
  * Lecture 4  : inverted index + Boolean AND query
  * Lectures 5-6: TF-IDF, Vector Space Model, cosine similarity (ranked retrieval)
  * Lecture 3  : content-based recommendation vs collaborative filtering (toy example)

This is a teaching demo on REAL cleaned ISOT news articles (the first 2,000 training articles).
The main web app already uses the same TF-IDF cosine idea in `src/recommender.py`.

Run:
    python lesson_demos/01_ir_and_recommender.py
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"

N_DOCS = 2000                              # keep the demo fast
BOOLEAN_QUERY = ["trump", "president"]     # AND query
RANKED_QUERY = "president trump announces a new policy"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def simple_tokens(text):
    """Lower-case and keep only English letters (no heavy NLP library needed)."""
    return re.findall(r"[a-z]+", text.lower())


def short(text, n=150):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."


def load_articles():
    frame = pd.read_csv(TRAIN_CSV, usecols=["content_clean", "label"]).fillna("")
    frame = frame.sample(n=N_DOCS, random_state=42).reset_index(drop=True)  # mix fake + real
    docs = frame["content_clean"].tolist()
    labels = ["fake" if int(label) == 1 else "real" for label in frame["label"]]
    return docs, labels


# ---------------------------------------------------------------------------
# PART A — Lecture 4: inverted index and Boolean AND
# ---------------------------------------------------------------------------
def build_inverted_index(docs):
    """word -> set of document numbers that contain it."""
    index = {}
    for doc_id, text in enumerate(docs):
        for word in set(simple_tokens(text)):
            index.setdefault(word, set()).add(doc_id)
    return index


def part_a_boolean_ir(docs):
    print("=" * 78)
    print("PART A — Lecture 4: Inverted index + Boolean AND")
    print("=" * 78)
    index = build_inverted_index(docs)
    print(f"Built an inverted index over {len(docs):,} articles ({len(index):,} unique words).")

    postings = [index.get(word, set()) for word in BOOLEAN_QUERY]
    for word, docs_with_word in zip(BOOLEAN_QUERY, postings):
        print(f"  postings['{word}'] -> {len(docs_with_word)} documents")

    # Boolean AND = intersection of the postings lists.
    matches = set.intersection(*postings) if postings else set()
    query = " AND ".join(BOOLEAN_QUERY)
    print(f"Query: {query}  ->  {len(matches)} matching articles")
    for doc_id in sorted(matches)[:3]:
        print(f"  doc {doc_id}: {short(docs[doc_id])}")
    print("Remember: Boolean retrieval only says MATCH / NO MATCH; it does not rank.\n")
    return index


# ---------------------------------------------------------------------------
# PART B — Lectures 5-6: ranked retrieval with TF-IDF + cosine
# ---------------------------------------------------------------------------
def part_b_ranked_ir(docs, labels):
    print("=" * 78)
    print("PART B — Lectures 5-6: TF-IDF vectors + cosine similarity ranking")
    print("=" * 78)
    vectorizer = TfidfVectorizer(stop_words="english", max_features=20_000)
    doc_vectors = vectorizer.fit_transform(docs)      # rows = documents, columns = words
    query_vector = vectorizer.transform([RANKED_QUERY])

    scores = cosine_similarity(doc_vectors, query_vector).ravel()
    best = np.argsort(-scores)[:5]
    print(f"Query: {RANKED_QUERY!r}")
    print("Top 5 ranked articles (cosine score, dataset label, snippet):")
    for rank, doc_id in enumerate(best, 1):
        print(f"  {rank}. score={scores[doc_id]:.3f}  [{labels[doc_id]}]  {short(docs[doc_id], 130)}")
    print("TF-IDF gives rare informative words more weight; cosine measures the angle between vectors.\n")
    return vectorizer, doc_vectors


# ---------------------------------------------------------------------------
# PART C — Lecture 3: content-based recommendation (real news articles)
# ---------------------------------------------------------------------------
def part_c_content_based(docs, labels, doc_vectors):
    print("=" * 78)
    print("PART C — Lecture 3: Content-based recommendation on news articles")
    print("=" * 78)
    query_id = 0
    scores = cosine_similarity(doc_vectors, doc_vectors[query_id]).ravel()
    scores[query_id] = -1                              # do not recommend the article itself
    best = np.argsort(-scores)[:3]

    print(f"Article the user is reading: [{labels[query_id]}] {short(docs[query_id], 120)}")
    print("Content-based recommendations (similar TF-IDF content):")
    for rank, doc_id in enumerate(best, 1):
        print(f"  {rank}. similarity={scores[doc_id]:.3f}  [{labels[doc_id]}]  {short(docs[doc_id], 120)}")
    print("The Flask app uses this same content-based idea (word TF-IDF + Sentence-BERT).\n")


# ---------------------------------------------------------------------------
# PART D — Lecture 3: collaborative filtering on a tiny TOY ratings table
# ---------------------------------------------------------------------------
def part_d_collaborative_filtering():
    print("=" * 78)
    print("PART D — Lecture 3: Collaborative filtering (tiny TOY example)")
    print("=" * 78)
    ratings = pd.DataFrame({
        "News":  [5.0, 4.0, 1.0, 2.0],
        "Tech":  [4.0, 5.0, 1.0, 1.0],
        "Sport": [np.nan, np.nan, 4.0, 4.0],
        "Music": [1.0, 1.0, 4.0, 5.0],
        "Film":  [np.nan, 2.0, 5.0, 4.0],
    }, index=["Alice", "Bob", "Cara", "Dan"])
    print("Toy user × item ratings (NaN = not rated yet):")
    print(ratings.to_string())

    # User-user similarity: compare rows. Missing values are treated as 0 ONLY for the toy cosine.
    similarity = cosine_similarity(ratings.fillna(0).to_numpy())

    def predict(user_name, item_name):
        """Weighted average of other users' ratings for this item, weighted by user similarity."""
        user_pos = list(ratings.index).index(user_name)
        item_ratings = ratings[item_name]
        weighted_sum, weight_total = 0.0, 0.0
        for other_pos, other_name in enumerate(ratings.index):
            if other_name == user_name or pd.isna(item_ratings[other_name]):
                continue
            weight = similarity[user_pos, other_pos]
            weighted_sum += weight * item_ratings[other_name]
            weight_total += abs(weight)
        return weighted_sum / weight_total if weight_total else float("nan")

    missing_items = [item for item in ratings.columns if pd.isna(ratings.loc["Alice", item])]
    predictions = {item: predict("Alice", item) for item in missing_items}
    print("\nSimilarity of Alice to other users (cosine):")
    for pos, name in enumerate(ratings.index):
        if name != "Alice":
            print(f"  Alice ↔ {name}: {similarity[0, pos]:.3f}")
    print("Predicted ratings for Alice (weighted average of similar users):")
    for item, value in predictions.items():
        print(f"  {item}: {value:.2f}")
    best_item = max(predictions, key=predictions.get)
    print(f"Recommended item for Alice: {best_item}")
    print("ISOT news has NO users and NO ratings, so collaborative filtering cannot be trained on it.")
    print("That is why the fake-news app only uses content-based similarity.\n")


def main():
    docs, labels = load_articles()
    print(f"Loaded {len(docs):,} real cleaned articles from {TRAIN_CSV.relative_to(ROOT)}\n")
    part_a_boolean_ir(docs)
    vectorizer, doc_vectors = part_b_ranked_ir(docs, labels)
    part_c_content_based(docs, labels, doc_vectors)
    part_d_collaborative_filtering()
    print("Done. Next lesson demo: 02_chatbot.py (chatbots and dialogue systems).")


if __name__ == "__main__":
    main()
