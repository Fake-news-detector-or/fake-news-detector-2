import math
import re
from pathlib import Path
from collections import Counter

import pandas as pd
from nltk.tokenize import TreebankWordTokenizer
from nltk.corpus import stopwords as nltk_stopwords


_tokenizer = TreebankWordTokenizer()


def normalize_text(text):
    text = str(text or "").lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def stop_words(words):
    try:
        blocked = set(nltk_stopwords.words("english"))
    except LookupError as exc:
        raise LookupError(
            "NLTK stopwords are missing. Run: python -m nltk.downloader stopwords"
        ) from exc
    return [word for word in words if word not in blocked]


def tokenization(text):
    words = _tokenizer.tokenize(normalize_text(text))
    return stop_words(words)


def term_document_matrix(documents):
    tokenized = [tokenization(text) for text in documents]
    document_count = len(tokenized)
    document_frequency = Counter()

    for words in tokenized:
        document_frequency.update(set(words))

    matrix = []
    for words in tokenized:
        counts = Counter(words)
        vector = {}
        for word, count in counts.items():
            tf = 1 + math.log10(count)
            idf = math.log10(document_count / document_frequency[word])
            vector[word] = tf * idf
        matrix.append(vector)

    return tokenized, matrix


def build_posting_lists(tokenized_documents):
    postings = {}
    for document_id, words in enumerate(tokenized_documents):
        for word in set(words):
            postings.setdefault(word, []).append(document_id)
    return postings


def posting_list(word, postings):
    return postings.get(word, []).copy()


def intersect_postings(first, second):
    result = []
    i = 0
    j = 0

    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            result.append(first[i])
            i += 1
            j += 1
        elif first[i] < second[j]:
            i += 1
        else:
            j += 1

    return result


def union_postings(first, second):
    result = []
    i = 0
    j = 0

    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            result.append(first[i])
            i += 1
            j += 1
        elif first[i] < second[j]:
            result.append(first[i])
            i += 1
        else:
            result.append(second[j])
            j += 1

    result.extend(first[i:])
    result.extend(second[j:])
    return result


def difference_postings(first, second):
    result = []
    i = 0
    j = 0

    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            i += 1
            j += 1
        elif first[i] < second[j]:
            result.append(first[i])
            i += 1
        else:
            j += 1

    result.extend(first[i:])
    return result


def cosine_similarity(first, second):
    common = set(first) & set(second)
    dot_product = sum(first[word] * second[word] for word in common)
    first_length = math.sqrt(sum(value * value for value in first.values()))
    second_length = math.sqrt(sum(value * value for value in second.values()))

    if not first_length or not second_length:
        return 0.0
    return dot_product / (first_length * second_length)


def jaccard_similarity(first, second):
    first = set(first)
    second = set(second)
    union = first | second

    if not union:
        return 0.0
    return len(first & second) / len(union)


def ranking(document_ids, scores, limit=5):
    return sorted(
        document_ids,
        key=lambda document_id: (-scores.get(document_id, 0.0), document_id)
    )[:max(0, int(limit))]


class NewsIndex:
    def __init__(self, folder):
        folder = Path(folder)
        news_path = folder / "news.csv.gz"

        if not news_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {news_path}")

        self.news = pd.read_csv(news_path)

        required = {"content_clean", "label"}
        missing = required - set(self.news.columns)
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

        test_path = folder / "char_svm_subject_holdout_test.csv.gz"
        if test_path.is_file():
            self.test = pd.read_csv(test_path)
        elif "split" in self.news.columns:
            self.test = self.news[self.news["split"] == "test"].copy()
        else:
            self.test = self.news.iloc[0:0].copy()

        self.documents_text = (
            self.news["content_clean"]
            .fillna("")
            .astype(str)
            .str[:600]
            .tolist()
        )

        self.tokenized_documents, self.matrix = term_document_matrix(
            self.documents_text
        )
        self.postings = build_posting_lists(self.tokenized_documents)
        self.all_documents = list(range(len(self.news)))

    def documents(self, term):
        result = set()
        for word in tokenization(term):
            result.update(posting_list(word, self.postings))
        return result

    def boolean_search(self, query):
        raw_tokens = re.findall(
            r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[a-zA-Z0-9]+",
            str(query or ""),
            flags=re.IGNORECASE
        )

        tokens = []
        for part in raw_tokens:
            operator = part.upper()

            if operator in {"AND", "OR", "NOT", "(", ")"}:
                tokens.append(operator)
            else:
                words = tokenization(part)
                tokens.extend(words)

        expanded_tokens = []
        for token in tokens:
            if expanded_tokens:
                previous = expanded_tokens[-1]
                previous_ends_value = (
                    previous not in {"AND", "OR", "NOT", "("}
                )
                current_starts_value = (
                    token not in {"AND", "OR", ")"}
                )

                if previous_ends_value and current_starts_value:
                    expanded_tokens.append("OR")

            expanded_tokens.append(token)

        tokens = expanded_tokens
        if not tokens:
            return set(), []

        position = 0

        def current():
            if position < len(tokens):
                return tokens[position]
            return None

        def parse_primary():
            nonlocal position
            token = current()

            if token == "(":
                position += 1
                result, words = parse_or()

                if current() != ")":
                    raise ValueError("Missing closing parenthesis.")

                position += 1
                return result, words

            if token is None or token in {"AND", "OR", "NOT", ")"}:
                raise ValueError("Expected a search term.")

            position += 1
            return set(posting_list(token, self.postings)), [token]

        def parse_not():
            nonlocal position

            if current() == "NOT":
                position += 1
                excluded, _ = parse_not()
                return set(self.all_documents) - excluded, []

            return parse_primary()

        def parse_and():
            nonlocal position
            result, words = parse_not()

            while current() == "AND":
                position += 1
                right_result, right_words = parse_not()
                result = set(
                    intersect_postings(sorted(result), sorted(right_result))
                )
                words.extend(right_words)

            return result, words

        def parse_or():
            nonlocal position
            result, words = parse_and()

            while current() == "OR":
                position += 1
                right_result, right_words = parse_and()
                result = set(
                    union_postings(sorted(result), sorted(right_result))
                )
                words.extend(right_words)

            return result, words

        matches, positive_words = parse_or()

        if position != len(tokens):
            raise ValueError("Unexpected operator or missing operator.")

        positive_words = list(dict.fromkeys(positive_words))
        return matches, positive_words


    def cosine_scores(self, query_words, document_ids):
        query_counts = Counter(query_words)
        document_count = len(self.tokenized_documents)

        query_vector = {}
        document_frequency = Counter()
        for words in self.tokenized_documents:
            document_frequency.update(set(words))

        for word, count in query_counts.items():
            if document_frequency[word] == 0:
                continue
            tf = 1 + math.log10(count)
            idf = math.log10(document_count / document_frequency[word])
            query_vector[word] = tf * idf

        return {
            document_id: cosine_similarity(
                query_vector, self.matrix[document_id]
            )
            for document_id in document_ids
        }

    def jaccard_scores(self, query_words, document_ids):
        query_set = set(query_words)
        return {
            document_id: jaccard_similarity(
                query_set, self.tokenized_documents[document_id]
            )
            for document_id in document_ids
        }

    def search(self, query, method="cosine", limit=5):
        query = str(query or "").strip()
        if not query:
            return []

        method = str(method).lower()
        if method not in {"cosine", "jaccard"}:
            raise ValueError("method must be 'cosine' or 'jaccard'")

        try:
            matches, query_words = self.boolean_search(query)
        except ValueError:
            return []

        if not matches:
            return []

        if query_words:
            if method == "cosine":
                scores = self.cosine_scores(query_words, matches)
            else:
                scores = self.jaccard_scores(query_words, matches)
        else:
            scores = {document_id: 0.0 for document_id in matches}

        ordered = ranking(matches, scores, len(matches))
        results = [
            self.item(document_id, scores[document_id])
            for document_id in ordered[:max(1, int(limit))]
        ]
        return {
            "results": results,
            "total_matches": len(matches),
            "returned": len(results),
            "requested": max(1, int(limit)),
            "method": method,
        }

    def item(self, index, score):
        article = self.news.iloc[index]
        label = "fake" if int(article["label"]) == 1 else "real"
        content = article.get("content_clean", "")

        if pd.isna(content):
            content = ""

        return {
            "id": int(index),
            "similarity": float(score),
            "label": label,
            "snippet": str(content)[:320]
        }
