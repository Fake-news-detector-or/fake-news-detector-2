"""NLP2 lesson demo 2 — Chatbots and Dialogue Systems (Lecture 7).

Three classic chatbot ideas from the lecture, in one simple file:
  1. Rule-based (pattern-action) bot, ELIZA style.
  2. Retrieval-based bot: finds the closest question in a small project FAQ using TF-IDF cosine.
  3. Frame/slot-based task helper, GUS style (fills "topic" and "detail" slots).

Response generation with an encoder-decoder is shown separately in 03_encoder_decoder.py.
This bot is NOT a large language model and needs no internet.

Run the scripted demo:
    python lesson_demos/02_chatbot.py
Chat interactively:
    python lesson_demos/02_chatbot.py --interactive
"""

import re
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Small project FAQ used by the retrieval-based chatbot
# (question, answer).  All answers are short and match our final results.
# ---------------------------------------------------------------------------
FAQ = [
    ("What is this project about?",
     "It detects fake news in English articles (ISOT dataset) using a TF-IDF baseline, LSTM, "
     "SBERT + SVM, and our improved cased character TF-IDF + SVM. It is a course project, "
     "not a fact-checking service."),
    ("What dataset do you use?",
     "ISOT (Fake.csv + True.csv): REAL news articles cleaned to 38,586 rows, with fake=1 and real=0. "
     "We remove Reuters datelines and boilerplate to reduce leakage."),
    ("What is the 2026 paper?",
     "Dell'Oglio et al. (2026), 'An Experimental Comparison of the Most Popular Approaches to Fake News "
     "Detection' (Information Sciences, arXiv:2603.25501). It compares 12 methods on 10 datasets and "
     "finds that high in-domain scores drop to about 0.50 on a different dataset."),
    ("How accurate is the model?",
     "On the paper's 60/20/20 cleaned-ISOT split, our cased character TF-IDF + SVM gets test accuracy "
     "0.9983 and F1 0.9981 (13 errors), vs the paper-style SVM's F1 0.9824 (122 errors). In the web app's "
     "chronological 70/15/15 split it gets accuracy 0.9984 and macro-F1 0.9961 (9 errors). These are "
     "in-domain style scores, not general fact-checking."),
    ("How does your improvement work?",
     "One change: keep capital letters and use character n-gram TF-IDF (char_wb, 3-5 characters, min_df=3, "
     "sublinear TF) instead of lower-cased word TF-IDF, while keeping the same Linear SVM family."),
    ("How can I improve the project further?",
     "Try other character n-gram settings, inspect the remaining errors, test on a second dataset "
     "(the most valuable next step), or add calibration/abstention. Tune only on validation and "
     "evaluate once on test."),
    ("How do I run the web app?",
     "From the project folder run 'python app.py', then open http://127.0.0.1:5057. For the simple "
     "experiment run 'python simple_paper_demo.py'."),
    ("What are the limitations?",
     "The high score comes from ISOT writing style and source artefacts, not from checking facts. "
     "Models drop to about 0.50 F1 on new datasets, and we did not run a cross-dataset test. "
     "ISOT is English, text-only, and has no users or ratings."),
    ("What is the recommender part?",
     "The app uses content-based similarity (word-bigram TF-IDF + Sentence-BERT cosine) to show five "
     "similar articles. Collaborative filtering is not used because ISOT has no users or ratings."),
]

# ---------------------------------------------------------------------------
# 1) Rule-based ELIZA-style responses (pattern -> reply)
# ---------------------------------------------------------------------------
ELIZA_RULES = [
    (r"\b(hello|hi|hey)\b", "Hello! I am a simple project chatbot. Ask me about the project, data, or paper."),
    (r"my name is ([a-z]+)", "Nice to meet you, {0}! What would you like to know about the project?"),
    (r"i (?:am|feel) (.+)", "Why do you feel {0}?"),
    (r"i (?:want|need) (.+)", "Why do you want {0}?"),
    (r"because (.+)", "Is that the real reason?"),
]


def rule_based_reply(text):
    lowered = text.lower().strip()
    for pattern, template in ELIZA_RULES:
        match = re.search(pattern, lowered)
        if match:
            groups = match.groups()
            return template.format(*groups)
    return "Tell me more."


def is_eliza_input(text):
    lowered = text.lower().strip()
    return any(re.search(pattern, lowered) for pattern, _ in ELIZA_RULES)


# ---------------------------------------------------------------------------
# 2) Retrieval-based bot: TF-IDF cosine between the user question and FAQ
# ---------------------------------------------------------------------------
class FAQRetriever:
    def __init__(self, faq):
        self.questions = [question for question, _ in faq]
        self.answers = [answer for _, answer in faq]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.questions)

    def search(self, user_question):
        query_vector = self.vectorizer.transform([user_question])
        scores = cosine_similarity(self.matrix, query_vector).ravel()
        best_id = int(scores.argmax())
        return self.questions[best_id], self.answers[best_id], float(scores[best_id])


class ProjectChatbot:
    """Retrieval first; fall back to ELIZA rules when nothing in the FAQ matches."""

    def __init__(self, threshold=0.25):
        self.retriever = FAQRetriever(FAQ)
        self.threshold = threshold

    def reply(self, text):
        # Greetings and personal statements are handled by the simple rule-based part.
        if is_eliza_input(text):
            return rule_based_reply(text), "rule-based (ELIZA style)"
        matched_question, answer, score = self.retriever.search(text)
        if score >= self.threshold:
            return answer, f"retrieval (matched: {matched_question!r}, cosine={score:.2f})"
        return rule_based_reply(text), "fallback rule ('Tell me more.')"


# ---------------------------------------------------------------------------
# 3) Frame/slot-based task helper (GUS style)
# ---------------------------------------------------------------------------
FRAME_ANSWERS = {
    ("paper", "idea"): "The paper compares 12 fake-news methods fairly on 10 datasets and shows that "
                       "high in-domain scores collapse on new datasets.",
    ("paper", "results"): "For ISOT, the paper reports about 0.99 F1 for LR/SVM and 1.00 for BERT. "
                          "On our cleaned split, our improved model gets F1 0.9981 (13 errors).",
    ("improvement", "idea"): "Keep capital letters and use cased character n-gram TF-IDF instead of "
                             "lower-cased word TF-IDF; keep the same Linear SVM.",
    ("improvement", "results"): "Test F1 rises from 0.9824 to 0.9981, errors drop from 122 to 13, "
                                "McNemar p is about 9.2e-29, and it is stable over 5 seeds.",
    ("data", "idea"): "ISOT has 38,586 cleaned English news articles: 21,194 real and 17,392 fake.",
    ("data", "results"): "The paper-style 60/20/20 split gives 23,151 train, 7,717 validation and "
                         "7,718 test articles.",
}


def run_frame_demo():
    print("=" * 78)
    print("3) FRAME / SLOT-BASED TASK HELPER (GUS style, Lecture 7)")
    print("=" * 78)
    frame = {"topic": None, "detail": None}

    def bot(text):
        print(f"  Bot : {text}")

    def user(text):
        print(f"  User: {text}")

    bot("I have a frame with two slots: topic and detail. Which topic do you want?")
    user("paper")
    frame["topic"] = "paper"
    print(f"  [slot filled] topic = {frame['topic']!r}")
    bot("Do you want the main idea or the results?")
    user("results")
    frame["detail"] = "results"
    print(f"  [slot filled] detail = {frame['detail']!r}")
    key = (frame["topic"], frame["detail"])
    if key in FRAME_ANSWERS:
        bot("Frame complete -> " + FRAME_ANSWERS[key])
    else:
        bot("Sorry, that combination is not in my frame.")
    print("A frame-based agent asks for missing slots, then answers from the completed frame.\n")


def run_scripted_demo():
    bot = ProjectChatbot()
    print("=" * 78)
    print("1) RULE-BASED (ELIZA STYLE): pattern matching + transformation")
    print("=" * 78)
    for text in ["Hello", "My name is Sara", "I feel worried about fake news"]:
        print(f"  User: {text}")
        print(f"  Bot : {rule_based_reply(text)}\n")

    print("=" * 78)
    print("2) RETRIEVAL-BASED: find the most similar FAQ question with TF-IDF cosine")
    print("=" * 78)
    print(f"FAQ size: {len(FAQ)} question-answer pairs; vector matrix: {bot.retriever.matrix.shape}\n")
    for text in [
        "what is this project",
        "what dataset do you use",
        "how accurate is it",
        "what is the 2026 paper",
        "how can I run the app",
        "what are the limitations",
    ]:
        answer, how = bot.reply(text)
        print(f"  User: {text}")
        print(f"  [{how}]")
        print(f"  Bot : {answer}\n")

    run_frame_demo()


def run_interactive():
    bot = ProjectChatbot()
    print("Simple project chatbot. Type 'quit' to stop.")
    print("Try: what is this project | how accurate is it | I feel confused\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit", "bye", ""}:
            print("Bot: Goodbye!")
            break
        answer, how = bot.reply(text)
        print(f"Bot [{how}]: {answer}\n")


def main():
    if "--interactive" in sys.argv:
        run_interactive()
    else:
        run_scripted_demo()


if __name__ == "__main__":
    main()
