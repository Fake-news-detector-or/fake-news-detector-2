"""Project chatbot: a small, transparent assistant for this fake-news project.

It follows the NLP2 Chatbots & Dialogue Systems lecture (Lecture 7) and needs
NO LLM, NO API key and NO internet.  Three classic layers + a session frame:

  1. Rules      - ELIZA-style replies for greetings, thanks and goodbye
                  (English + Arabic).
  2. Retrieval  - TF-IDF cosine similarity between the user's question and a
                  small FAQ of project + lecture questions (English + Arabic).
  3. Session    - a tiny frame/slot state remembers the last topic, so
                  follow-ups like "tell me more" or "why?" work across turns.
  4. Context    - the web page may send its latest analysis result, so
                  questions like "explain my last analysis" are answered from it.

Anything else gets a friendly fallback plus suggested questions.  The FAQ
covers simple questions ("what is this?"), project facts, the core section
concepts (TF-IDF, SVM, LSTM, metrics, overfitting, ...) and the lesson demos.

Used by POST /api/chat (app.py) and the floating chat popup in index.html
(click the round button at the bottom-right and the chat opens above it).
Try it from the command line:

    python -m src.chatbot "How accurate is the improved model?"
    python -m src.chatbot              (interactive; remembers the topic)
"""

import difflib
import re
import sys

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_MESSAGE_CHARS = 500
DEFAULT_THRESHOLD = 0.20
# Filler / question helper words that carry no topic signal.  Removing them
# lets "what is tf-idf", "what does tf-idf mean" and "define tf-idf" all
# collapse onto the same topic words and match the same FAQ entry.
_STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) | {
    "please", "tell", "show", "give", "want", "need", "ok", "okay",
    "does", "did", "doing", "define", "mean", "meaning",
})

# ---------------------------------------------------------------------------
# Small text cleaning so English and Arabic questions match the FAQ reliably
# ---------------------------------------------------------------------------
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_ARABIC_MARKS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
_CONTRACTIONS = {
    "what's": "what is", "whats": "what is", "what're": "what are",
    "that's": "that is", "it's": "it is", "who's": "who is", "how's": "how is",
    "where's": "where is", "don't": "do not", "dont": "do not",
    "doesn't": "does not", "didn't": "did not", "can't": "can not",
    "cant": "can not", "won't": "will not", "i'm": "i am", "you're": "you are",
    "we're": "we are", "they're": "they are", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "there's": "there is", "here's": "here is", "let's": "let us",
}
_CONTRACTION_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(key) for key in _CONTRACTIONS) + r")\b"
)


def _normalize(text):
    """Lowercase English, expand contractions and unify Arabic spelling."""
    text = str(text or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    text = _CONTRACTION_RE.sub(lambda m: _CONTRACTIONS[m.group(0)], text)
    text = _ARABIC_MARKS_RE.sub("", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# FAQ knowledge base.  Each entry: (intent, example questions, answer)
# Numbers match the saved results in research_paper/results and models/.
# ---------------------------------------------------------------------------
FAQ_EN = [
    ("about",
     ["what is this project about", "what is this project", "what does this app do",
      "what is this website", "tell me about the project", "what is this app",
      "what can you do", "what can i ask", "help", "summarize the project",
      "summary of the project", "give me a summary", "what is the main idea",
      "what is this", "what's this", "what is it", "what is that", "what is this thing",
      "what does this do", "what does this website do", "what does this page do",
      "what is the goal", "what is the goal of this project", "what is the purpose",
      "what is the problem", "what problem does it solve", "explain this",
      "explain the project", "explain the project simply", "explain simply",
      "i don't understand", "i dont understand", "can you help me", "help me",
      "tell me something", "tell me something about the project", "what is this about"],
     "This is a fake-news detection web app built for an NLP2 course project. Paste an English news "
     "article and it compares four models — TF-IDF + Logistic Regression, LSTM, SBERT + SVM, and our "
     "improved cased character TF-IDF + SVM (the primary model) — to estimate whether the writing style "
     "looks fake or real. It also finds similar news and includes this chat assistant. It learns style, "
     "not facts, so treat the verdict as a signal, not a fact-check."),

    ("how_to_use",
     ["how do i use this app", "how to use this app", "how do i use the website",
      "how does the app work", "how do i analyze an article", "how to analyze an article",
      "how does this page work", "what do the buttons do", "how to get started",
      "where do i paste the article", "what can i click", "what do i click"],
     "Paste a headline and article text (or click 'Load random test article'), then press 'Analyze "
     "article'. You get a Real/Fake stamp, calibrated per-model probabilities, a disagreement warning, "
     "and the words or character n-grams that pushed the linear models. 'Find similar news' lists five "
     "related dataset articles."),

    ("dataset",
     ["what dataset do you use", "what dataset is this", "what data do you use", "what data is used",
      "where does the data come from", "how many articles are in the dataset", "tell me about the dataset",
      "what is isot", "isot dataset", "fake.csv true.csv"],
     "ISOT (Fake.csv + True.csv) has 44,898 raw English news articles. After leakage-aware cleaning — "
     "removing Reuters datelines, links, boilerplate and duplicate headlines across splits — 38,586 "
     "remain: 17,392 fake and 21,194 real. It is real data, but English-only and biased in sources "
     "and topics."),

    ("cleaning",
     ["what is data leakage", "why did you clean the data", "how do you clean the data",
      "what did you remove from the data", "what is leakage-aware cleaning", "why remove reuters",
      "what is leakage", "duplicate headlines"],
     "Raw ISOT is 'too easy': real articles often include Reuters datelines and fake ones include "
     "different site boilerplate, so a model could learn the source instead of style. Cleaning strips "
     "those artefacts (links, Reuters, 'Featured image', boilerplate) and duplicate headlines stay in "
     "one split. That makes the cleaned data fairer — and means our absolute scores are not directly "
     "comparable to the paper's raw-ISOT table."),

    ("paper",
     ["what is the 2026 paper", "what is the paper", "what paper are you based on",
      "tell me about the paper", "who wrote the paper", "delloglio", "what does the paper compare",
      "research paper"],
     "The 2026 paper is Dell'Oglio, Bondielli, Marcelloni & Passaro, 'An Experimental Comparison of "
     "the Most Popular Approaches to Fake News Detection' (Information Sciences, "
     "doi:10.1016/j.ins.2026.123407; arXiv:2603.25501). It compares 12 approaches on 10 fake-news "
     "datasets and shows that high in-domain scores can drop to about 0.50 F1 on a new dataset."),

    ("replication",
     ["what did you replicate from the paper", "how did you replicate the paper",
      "what are the baseline results", "what are the baselines", "what is the logistic regression result",
      "what is the naive bayes result", "what is the baseline svm score", "paper replication", "replicate",
      "what is the baseline f1", "baseline f1 score", "what is the baseline accuracy"],
     "We replicated the paper's classical ISOT baselines under its stratified 60/20/20 split on cleaned "
     "ISOT: TF-IDF + Logistic Regression (F1 0.9823), TF-IDF + Linear SVM (F1 0.9824, accuracy 0.9842, "
     "122 errors) and Multinomial Naive Bayes (F1 0.9260). We did not reproduce the paper's CNN, "
     "BiLSTM, BERT or DeBERTa models, or its other nine datasets."),

    ("improvement",
     ["what is your improvement", "what did you improve", "what did you change from the paper",
      "what is the one structural change", "what is the improved model", "how is your model different",
      "what is cased character tfidf", "character n-gram tfidf", "what is cased tf idf",
      "what is cased character tf idf", "improvement", "what is the one change",
      "what is the structural change", "what is the main contribution", "main contribution"],
     "One structural change: lower-cased word TF-IDF became cased character 3–5-gram TF-IDF "
     "(analyzer='char_wb', ngram_range=(3, 5), lowercase=False, min_df=3, max_features=200000, "
     "sublinear_tf=True), with the same Linear SVM family (C=4, class_weight='balanced'). It was chosen "
     "on validation only."),

    ("accuracy",
     ["how accurate is the model", "what is the accuracy", "what is the model accuracy",
      "how accurate is the improved model", "what are the results", "how accurate is it",
      "how good is the model", "what is the test accuracy", "accuracy f1 score",
      "what are the metrics", "is it better than the paper", "how accurate is the improved svm",
      "how much better than the paper", "how does it compare to the paper"],
     "Accuracy is the share of predictions that are correct, and F1 balances precision and recall. "
     "Paper protocol (60/20/20 on cleaned ISOT): accuracy 0.9983, F1 0.9981, 13 errors — up from the "
     "paper-style SVM's F1 0.9824 and 122 errors. App protocol (chronological 70/15/15, 5,733 test "
     "articles): accuracy 0.9984, macro-F1 0.9961, 9 errors. These are in-domain ISOT style scores, "
     "not fact-checking accuracy."),

    ("significance",
     ["is the improvement statistically significant", "is the gain statistically significant",
      "what is the p value", "what is the mcnemar test result", "what is the confidence interval",
      "is the result stable", "how stable is the model across seeds", "five seeds", "5 seeds",
      "significance", "ablation results", "p-value", "is the improvement significant",
      "is it statistically significant", "is the gain significant", "is the difference significant",
      "is it significant", "significant improvement"],
     "Yes. On the same 7,718-article test split the F1 gain is +0.0157 with a 95% bootstrap CI of "
     "[+0.0127, +0.0189], and an exact McNemar test gives p ≈ 9.2e-29 (113 articles fixed vs 4 broken). "
     "Across five split seeds the mean F1 is 0.9985 ± 0.0006 vs 0.9817 ± 0.0018 for the baseline, and "
     "every ablation is worse than the final model."),

    ("why_it_works",
     ["why does the improvement work", "why does char tfidf work", "why character n grams help",
      "why do character n grams help", "how does your improvement work", "why does keeping case help",
      "why does it work better", "why does it work", "why do character n grams help",
      "why char n grams", "character ngrams", "character n grams",
      "what are character ngrams"],
     "Default word TF-IDF lowercases text, so it loses capitalisation, punctuation and word shape. "
     "Character 3–5-grams keep case and read substrings, so they capture signals like 'Trump' vs "
     "'trump', ALL-CAPS words, quote marks, exclamation marks and suffixes such as -ed/-ing, and they "
     "handle typos or unseen words better. The classifier stays a linear SVM — only the feature view "
     "changed."),

    ("primary_model",
     ["which model is used", "which model is the primary model", "what is the best model",
      "which model wins", "what models are in the app", "how many models are in the app",
      "primary model", "which model should i trust", "which model does the app use",
      "which model does the app load", "which model does the app pick", "what is the primary model",
      "which is the primary model"],
     "The app loads four models — LSTM, TF-IDF + Logistic Regression, SBERT + SVM and our cased "
     "character TF-IDF + SVM — and picks the primary model by validation macro-F1. With the saved "
     "models that is the improved char TF-IDF + SVM. If models disagree, the page shows a warning, "
     "and every score is labelled a style signal."),

    ("limitations",
     ["what are the limitations", "what are the weaknesses", "what are the drawbacks",
      "is this a fact checker", "does it check facts", "can it generalise to new datasets",
      "can it generalize", "cross dataset test", "what can it not do", "limitations of the project",
      "can i trust the result", "should i trust the verdict", "is the result reliable"],
     "High scores come from ISOT's source and writing-style patterns, not truth verification. Our "
     "dataset is leakage-cleaned, so absolute numbers are not directly comparable to the paper's "
     "raw-ISOT table; we did not test on an external dataset (the paper shows F1 can fall to about "
     "0.50); and ISOT is English, text-only and has no users or ratings."),

    ("similar_news",
     ["how does find similar news work", "how does the recommender work",
      "how do you recommend similar news", "what is the similar news recommender",
      "how does similar news work", "do you use collaborative filtering for similar news",
      "why no collaborative filtering for similar news", "similar news recommendation system"],
     "'Find similar news' is content-based retrieval: word-bigram TF-IDF cosine plus Sentence-BERT "
     "cosine when the verified embedding cache is available. Each result shows its ISOT dataset label "
     "and a match score — a ranking signal, not a probability. Collaborative filtering is not used "
     "because ISOT has no users, ratings or interaction history."),

    ("explanations",
     ["what do the top words mean", "what do the character n grams mean", "how do you explain a prediction",
      "why did the model predict fake", "what are top words", "feature importance", "explainable ai",
      "what do the chips mean"],
     "The app shows the features with the largest positive or negative contribution (feature value × "
     "model weight) for the linear models. Positive top words or n-grams pushed toward fake, negative "
     "ones toward real. They are clues the model used, not proof: a token like 'Trump' can push toward "
     "fake simply because it appeared more often in ISOT's fake training articles."),

    ("run_app",
     ["how do i run the app", "how do i run the project", "how to start the app", "how to run the server",
      "what command starts the app", "python app.py", "how do i install", "how to run the project",
      "what is the url of the app", "how do i run it", "how do i start it"],
     "From the project folder run 'python app.py'; it prepares data/models if needed and serves "
     "http://127.0.0.1:5057. For the quick paper experiment run 'python simple_paper_demo.py' "
     "(~2 minutes), and for tests run 'python -m pytest tests -q'. Dataset download details and the "
     "Kaggle link are in README.md."),

    ("chatbot",
     ["who are you", "what are you", "are you an ai", "are you chatgpt", "do you use an llm",
      "how do you work", "how does this chatbot work", "what can i ask you",
      "tell me about yourself", "are you a real chatbot", "what are you exactly",
      "are you a real person", "are you human", "do you use chatgpt", "who made you"],
     "I'm a lightweight project assistant following the NLP2 Chatbots lecture: rule-based replies for "
     "greetings, TF-IDF cosine retrieval over a project FAQ, and a small frame/slot session that can "
     "read your latest analysis result. No LLM, no internet and no API key. Ask me simple questions "
     "like 'what is this?', project facts (paper, data, models, results, team), section concepts "
     "(TF-IDF, SVM, LSTM, precision/recall, overfitting, cosine similarity, ...) or 'explain my last "
     "analysis' — in English or Arabic. I can still be wrong; detailed answers are in REPORT.md."),

    ("course_map",
     ["how does this cover nlp2", "which nlp2 chapters are covered", "what lectures does the project cover",
      "does it cover all lectures", "course map", "nlp2 chapters", "what course is this for",
      "what is this course about", "what is this subject about", "what did you learn in nlp2",
      "what do you study in nlp2", "what topics does this course cover",
      "what subjects does the course cover", "what is this course", "what is the subject about"],
     "The project covers Chapters 1–6 of the available NLP2 lectures: text classification (LR, SVM, NB, "
     "LSTM), recommender systems (content-based retrieval), information retrieval and ranked IR "
     "(inverted index, TF-IDF cosine), machine-translation ideas (a toy GRU encoder–decoder demo), and "
     "chatbots (ELIZA rules, retrieval bot, frame/slot demo plus this in-app assistant). Chapters 7–9 "
     "(ASR, neural LM, end-to-end) are not in the available lectures."),

    ("team",
     ["who did what in the team", "what are the team roles", "team members", "what are the team roles", "who is person 6",
      "how did you divide the work", "group roles", "how many people in the team",
      "how many people are in the team", "how many team members are there",
      "how many members are in the team", "what is the team size"],
     "Seven roles matching the class poll: Person 1 (preprocessing), Person 2 (embedding), Persons 3–4 "
     "(RNN models), Persons 5–6 (LSTM models; Person 6 also owns the 2026 paper, improvement and "
     "significance), Person 7 (deployment). The presentation follows the pipeline in that order."),

    ("presentation",
     ["where is the presentation", "how many slides are in the presentation",
      "what is the presentation about", "powerpoint", "ppt", "slides", "presentation"],
     "The final deck is Fake_News_Detection_NLP2_Presentation.pptx — 17 slides, 16:9, with speaker notes "
     "on every slide — plus a PDF preview next to it. Rebuild it with 'python docs/make_presentation.py'."),

    ("tests",
     ["are there tests", "how do i run the tests", "is the project tested", "what do the tests cover",
      "pytest", "unit tests"],
     "Yes. Pytest covers cleaning, encoding, chronological title-grouped splits, leakage checks, the "
     "Flask endpoints (including /api/chat and similar news) and an end-to-end improved-SVM "
     "train-and-serve flow. Run 'python -m pytest tests -q'."),

    ("splits",
     ["what are the train test splits", "how did you split the data", "what is the 60 20 20 split",
      "what is the 70 15 15 split", "why two different splits", "validation test split", "data splits",
      "what are the two protocols", "what is the difference between the two splits",
      "difference between the two protocols", "what is the test set size", "how big is the test set",
      "how many test articles"],
     "Two protocols are kept separate: (1) the paper's stratified 60/20/20 split on cleaned ISOT — "
     "23,151 train / 7,717 validation / 7,718 test — for research comparisons; (2) the app's "
     "chronological, title-grouped 70/15/15 split — 27,051 / 5,802 / 5,733 — for serving. Validation "
     "is used for tuning; the test split is reported once."),

    ("labels",
     ["how are articles labeled", "what do fake and real labels mean", "who labelled the data",
      "what does label 1 mean", "are the labels fact checked", "ground truth labels"],
     "ISOT labels come from the original dataset: Fake.csv articles are label 1 and True.csv articles "
     "are label 0. They reflect the dataset's source labels, not an independent fact-check of every "
     "story."),

    ("deep_learning",
     ["why not use bert in the main model", "why didn't you use bert for the classifier",
      "did you use transformers", "is there an llm in the project", "did you use chatgpt",
      "what about deep learning", "why not use a neural network as the main model",
      "did you reproduce bert or deberta", "is this project using deep learning"],
     "We deliberately kept the project small and explainable: the paper's classical TF-IDF linear "
     "baselines give a clean before/after, and the improvement changes only the feature view. We did "
     "not reproduce the paper's neural or transformer models (CNN, BiLSTM, BERT, DeBERTa) or build a "
     "generative LLM. The LSTM and SBERT + SVM in the app are separate app models trained from scratch."),

    ("remaining_errors",
     ["what are the remaining errors", "is the model perfect", "does the model make mistakes",
      "what are the 13 errors", "why is it not 100 percent accurate", "next steps", "future work"],
     "The improved model still makes 13 errors out of 7,718 test articles under the paper protocol "
     "(9 out of 5,733 in the app split). A full qualitative error analysis is not done yet; inspecting "
     "those remaining mistakes and testing on a second dataset are the honest next steps."),

    # --- Chatbot lesson (Lecture 7) and the standalone lesson_demos/ files -----
    ("lesson_chatbot",
     ["how does this chatbot follow the chatbot lesson", "explain the chatbot lecture",
      "what is the chatbot lesson about", "chatbot lecture", "lesson 7 chatbot",
      "rule based retrieval frame slot", "eliza retrieval frame", "how is the in app chatbot built",
      "chatbot from lesson", "which chatbot designs does this bot use", "what is a chatbot",
      "what is chatbots", "define chatbot", "what is the chatbots lecture about",
      "what is lecture 7 about", "what is the lecture about chatbots"],
     "A chatbot is a program that talks with users in natural language. This assistant combines the "
     "three classic designs from the NLP2 Chatbots lecture (Lecture 7): (1) rule-based ELIZA-style "
     "replies for greetings and small talk, (2) a retrieval-based bot that compares your question with "
     "project FAQ examples using TF-IDF cosine, and (3) a small frame/slot state that remembers the "
     "topic of the session so follow-ups like 'tell me more' or 'why?' work. The standalone "
     "lesson_demos/02_chatbot.py demonstrates the same three ideas on a 9-question FAQ, while this "
     "in-app assistant adds more FAQ entries, Arabic, and your latest analysis result."),

    ("lesson_eliza",
     ["what is eliza", "explain rule based chatbot", "how do eliza rules work", "rule based bot",
      "pattern action chatbot", "what is a rule based chatbot"],
     "A rule-based chatbot (ELIZA style) maps patterns in the user's message to canned replies — for "
     "example a regex that recognises greetings or 'my name is X' and transforms the captured group "
     "into 'Nice to meet you, Sara!'. It is simple, predictable and offline, but it only handles "
     "situations its rules cover. Here rules handle greetings/thanks/goodbye, and the standalone "
     "lesson_demos/02_chatbot.py also shows ELIZA-style pattern transformation."),

    ("lesson_retrieval",
     ["what is a retrieval based chatbot", "how does the retrieval chatbot work",
      "how does this chatbot find answers", "tfidf cosine faq", "retrieval based bot",
      "how does the bot choose an answer"],
     "A retrieval-based chatbot does not generate text: it stores question–answer pairs, turns every "
     "question into a TF-IDF vector, and returns the answer whose stored question has the highest "
     "cosine similarity to your message (unigrams + bigrams, English stop words, threshold 0.20). If "
     "the score is too low or the content words are unknown, it falls back to suggested questions. "
     "lesson_demos/02_chatbot.py shows the same idea on 9 FAQ pairs."),

    ("lesson_frame",
     ["what is a frame and slot chatbot", "what is gus frame slot", "what is frame slot filling",
      "how does the chatbot remember context", "how does session memory work",
      "frame slot architecture", "what is a frame based agent"],
     "A frame/slot agent fills a small template (frame) with information collected across the dialogue "
     "— GUS-style slots such as topic and detail, one slot per turn. This assistant keeps a tiny "
     "session frame: the last matched topic (for example 'improvement') plus your latest analysis "
     "result from the page. Each /api/chat reply returns an updated 'state' object that the browser "
     "sends back on the next message, which is how follow-ups like 'tell me more' or 'why?' work. "
     "The standalone GUS-style demo is run_frame_demo() in lesson_demos/02_chatbot.py."),

    ("session",
     ["what do you remember in this session", "what is in your session state",
      "do you remember our conversation", "what is your session memory", "session state",
      "what do you remember about me"],
     "This chat keeps a small frame in the browser session: the last matched topic, the turn count, "
     "and your latest analysis result from the page. Nothing is written to a server database."),

    ("lesson_encoder",
     ["what is the encoder decoder demo", "how does the encoder decoder work",
      "what is the translation demo", "seq2seq demo", "gru encoder decoder", "encoder decoder lesson"],
     "lesson_demos/03_encoder_decoder.py demonstrates the Lecture 8 seq2seq idea on a tiny task: a GRU "
     "encoder reads three digits into a final hidden state (the context vector), then a GRU decoder "
     "generates the reversed sequence one token at a time. It trains on 100 sequences and reaches "
     "23/25 = 92% exact match on unseen test sequences (~20 seconds on CPU). It is a toy teaching "
     "demo, not a translation system."),

    ("lesson_ir",
     ["what is the ir demo", "what does the inverted index demo show",
      "show me the trump and president query", "what does the recommender demo show",
      "lesson 4 inverted index", "information retrieval demo"],
     "lesson_demos/01_ir_and_recommender.py builds a real inverted index over 2,000 cleaned ISOT "
     "articles (27,362 unique words): 'trump' appears in 1,198 documents, 'president' in 1,119, and "
     "the Boolean AND query 'trump AND president' returns 839. It also ranks documents with TF-IDF "
     "cosine, shows content-based recommendations on a real article, and uses a tiny ratings table to "
     "explain collaborative filtering (which ISOT cannot support: no users or ratings)."),

    ("sbert",
     ["what is sbert", "what is sentence bert", "how does sbert work", "what is sbert svm", "sbert",
      "what is sentence bert used for"],
     "Sentence-BERT (all-MiniLM-L6-v2) maps text to a dense embedding, so semantically similar "
     "articles are close in vector space. In the app it powers SBERT + SVM (accuracy 0.9707, "
     "macro-F1 0.9269 on the app split) and adds semantic cosine scores to 'Find similar news' when "
     "the verified embedding cache exists."),

    ("threshold",
     ["what is the threshold", "what threshold do you use", "what is the decision threshold",
      "how do you choose the threshold", "what is the 0.47 threshold", "decision threshold"],
     "The improved char TF-IDF + SVM uses a validation-tuned decision threshold of 0.47 (C=4, "
     "class_weight='balanced'): P(fake) at or above 0.47 is labelled fake. Other models keep their own "
     "thresholds (for example 0.65 for TF-IDF + Logistic Regression and 0.80 for the LSTM). The app "
     "compares each model's score with its own threshold instead of assuming 0.5."),

    ("app_models",
     ["what is the accuracy of the lstm", "how accurate is the lstm", "how accurate is logistic regression",
      "how accurate is sbert svm", "compare the four models", "what are the app model scores",
      "what is the lstm accuracy in the app", "what are the four model scores"],
     "On the app's chronological 70/15/15 test split (5,733 articles): TF-IDF + Logistic Regression "
     "accuracy 0.9918, macro-F1 0.9795; LSTM 0.9838, macro-F1 0.9596; SBERT + SVM 0.9707, macro-F1 "
     "0.9269; and our improved cased character TF-IDF + SVM 0.9984, macro-F1 0.9961 with 9 errors. "
     "The app picks the primary model by validation macro-F1."),

    ("language",
     ["does it work on arabic", "does it work on arabic news", "does it support arabic",
      "what languages are supported", "is the dataset english only", "does it work on other languages",
      "can i analyze arabic articles"],
     "The fake-news models are trained and evaluated on English ISOT articles only, so they are not "
     "validated for Arabic or other languages. The chat assistant itself understands common Arabic "
     "questions, but the classifier is English-only."),

    ("calibration",
     ["what does calibrated probability mean", "what is calibration", "what is a calibrated probability",
      "why are probabilities calibrated", "what is temperature scaling"],
     "A calibrated probability is adjusted on validation data (for example temperature scaling for the "
     "LSTM) so predicted probabilities are more trustworthy than raw scores. The app still compares "
     "each model's P(fake) with its own validation-tuned threshold and shows a disagreement warning — "
     "and still calls the output a style signal, not proof."),

    ("chat_help",
     ["how do i clear the chat", "how do i reset the chat", "how do i close the chat",
      "how do i open the chat", "where is the chat", "where is the chat button", "new chat",
      "how do i use the chat", "how do i start a new chat", "where is the chat popup"],
     "Click the round blue chat button at the bottom-right (or the little teaser next to it) and the "
     "chat pops up right above the circle. Type your question and press Enter (Shift+Enter for a new "
     "line). In the chat header, the refresh icon starts a new chat (clears messages and the session "
     "state) and the X closes the popup (Esc works too). The conversation is kept only in this browser "
     "tab's memory and is sent only to your local Flask app."),

    # --- Section / lecture concepts (simple definitions linked to the project) ---
    ("concept_ml",
     ["what is artificial intelligence", "what is ai", "what is machine learning", "what is ml",
      "what is deep learning", "what is supervised learning", "what is unsupervised learning",
      "what is the difference between ai and machine learning", "what is a model",
      "what is training a model", "what is a label", "what is a neural network",
      "what is an artificial neural network", "what are neural networks"],
     "Artificial intelligence (AI) is the broad idea of machines doing tasks that normally need human "
     "intelligence. Machine learning (ML) is the part where a program learns patterns from data instead "
     "of hand-written rules; a neural network is a set of connected layers of weighted units that learn "
     "patterns, and deep learning uses neural networks with many layers. This project is supervised ML: "
     "models learn from labelled ISOT articles (fake / real) and predict a label for a new article. We "
     "mostly compare classical TF-IDF linear models, with LSTM and SBERT + SVM as separate app models; "
     "the chat assistant itself is rules + retrieval, not ML."),

    ("concept_nlp",
     ["what is nlp", "what is natural language processing", "define nlp",
      "what does nlp stand for", "why is nlp hard", "what is natural language understanding"],
     "NLP (Natural Language Processing) is the field that helps computers work with human text and "
     "speech — for example classifying an article, retrieving documents, translating, or chatting. "
     "This NLP2 project applies NLP to fake-news detection (text classification), plus ranked "
     "retrieval, an encoder–decoder demo and a small rule/retrieval chatbot."),

    ("concept_text_classification",
     ["what is text classification", "what is document classification", "what is a text classifier",
      "how does text classification work", "what is a classification model", "what is sentiment analysis",
      "what is spam detection", "what is a class label"],
     "Text classification assigns a label to a piece of text. A supervised model trains on labelled "
     "examples, turns text into features (here TF-IDF weights), learns which features point to each "
     "label, and predicts on unseen text. This project classifies English news articles as fake or "
     "real; sentiment analysis and spam filtering are the same idea with different labels."),

    ("concept_features",
     ["what is feature extraction", "what is feature engineering", "what is a feature",
      "what is bag of words", "what is bow", "what is n gram", "what is ngram", "what is an n gram",
      "what is unigram", "what is bigram", "what is character n gram", "what is a character ngram",
      "what are features in machine learning"],
     "Feature extraction turns raw text into numbers a model can use. A bag of words just counts "
     "words; an n-gram is a run of n tokens (unigram = one word, bigram = two words, character "
     "3–5-grams = 3–5 letters inside a word). TF-IDF then weights those features. The baseline here "
     "uses word unigrams + bigrams; our improved model uses cased character 3–5-grams, which keeps "
     "capitalisation, punctuation and suffix cues."),

    ("concept_preprocessing",
     ["what is text preprocessing", "what is preprocessing", "what is tokenization", "what is stemming",
      "what is lemmatization", "what are stop words", "what is lowercasing", "why preprocess text",
      "what is a token"],
     "Text preprocessing cleans and standardises raw text before features are built: lowercasing, "
     "tokenization (splitting text into words or tokens), removing stop words or noise, and "
     "stemming / lemmatization (cutting words to a shared root or dictionary form). This project's "
     "TF-IDF uses word unigrams + bigrams with English stop words removed; the improved model skips "
     "lowercasing and reads cased character 3–5-grams instead, on top of leakage-aware data cleaning."),

    ("concept_tfidf",
     ["what is tf idf", "what is tfidf", "what is tf-idf", "define tf idf", "explain tf idf",
      "explain tf-idf", "what does tf idf mean", "what does tf-idf stand for", "why use tf idf",
      "tf idf meaning", "what is term frequency inverse document frequency", "what is idf",
      "tfidf meaning"],
     "TF-IDF scores each word (or n-gram) by how often it appears in a document (TF) multiplied by how "
     "rare it is across all documents (IDF), so very common words score low and topic words score high. "
     "The word TF-IDF baseline turns an article into weighted unigrams + bigrams; our improved version "
     "does the same for cased character 3–5-grams; the same TF-IDF idea also powers ranking and this "
     "chatbot's FAQ retrieval."),

    ("concept_svm",
     ["what is svm", "what is a linear svm", "what is support vector machine", "explain svm",
      "what does svm stand for", "define svm", "how does an svm work", "what is a separating hyperplane",
      "what is a margin in svm", "linear svm meaning", "svm meaning"],
     "A Support Vector Machine (SVM) is a supervised classifier that finds the boundary with the widest "
     "margin between classes. With text features, a linear SVM learns one weight per word or n-gram and "
     "adds them up to choose fake or real; class_weight='balanced' compensates for class sizes. Our "
     "Linear SVM is the model around the one improvement: word TF-IDF gives F1 0.9824, cased character "
     "TF-IDF gives F1 0.9981 on the paper split."),

    ("concept_logreg",
     ["what is logistic regression", "explain logistic regression", "define logistic regression",
      "how does logistic regression work", "what is the sigmoid function"],
     "Logistic regression is a linear classifier: it takes a weighted sum of the features, turns it "
     "into a probability with the sigmoid function, and picks a class using a threshold. It is fast and "
     "interpretable. In this project TF-IDF + Logistic Regression is a paper replication baseline "
     "(F1 0.9823 on the paper split, 0.9918 accuracy on the app split) and one of the four models in "
     "the app."),

    ("concept_nb",
     ["what is naive bayes", "what is multinomial naive bayes", "explain naive bayes", "define naive bayes",
      "how does naive bayes work", "what is bayes theorem"],
     "Multinomial Naive Bayes is a probabilistic classifier that counts how often each word appears in "
     "each class and applies Bayes' theorem, assuming words are independent given the class (a 'naive' "
     "assumption). It is very fast and a classic text-classification baseline. We replicated it on "
     "TF-IDF features: F1 0.9260 on the paper split, the weakest of the classical baselines."),

    ("concept_lstm",
     ["what is lstm", "what is an lstm", "what is long short term memory", "explain lstm",
      "how does lstm work", "what are lstm gates", "what does lstm stand for", "lstm meaning"],
     "An LSTM (Long Short-Term Memory) is a recurrent neural network built to keep information over long "
     "sequences. Three gates (input, forget, output) decide what to store, keep or reveal in its cell "
     "state, which helps with long texts. In the app the LSTM is trained from scratch on token "
     "sequences (accuracy 0.9838, macro-F1 0.9596 on the app split); we did not reproduce the paper's "
     "BiLSTM."),

    ("concept_rnn",
     ["what is rnn", "what is a recurrent neural network", "explain rnn", "what is gru",
      "what is gated recurrent unit", "what is a hidden state", "what does rnn stand for",
      "difference between rnn and lstm"],
     "A recurrent neural network (RNN) processes a sequence step by step and carries a hidden state from "
     "one token to the next, so word order matters. Plain RNNs forget long-range context; GRUs and LSTMs "
     "add gates to keep useful information. The LSTM in the app is an RNN variant, and the toy "
     "encoder–decoder demo uses GRUs."),

    ("concept_embedding",
     ["what is an embedding", "what are embeddings", "what is word embedding", "what is word2vec",
      "what is glove", "what is fasttext", "embedding meaning", "what is a vector representation",
      "what is sentence embedding", "what are word vectors"],
     "An embedding is a dense vector of numbers that represents a word or a whole sentence so texts with "
     "similar meaning sit close together. Word2Vec, GloVe and FastText learn word vectors from context; "
     "Sentence-BERT (SBERT) encodes a full sentence. This project uses TF-IDF for its main fake-news "
     "models, SBERT for the SBERT + SVM app model and semantic similar-news scores, and TF-IDF cosine "
     "for FAQ retrieval."),

    ("concept_transformers",
     ["what is bert", "what is a transformer", "what is a transformer model", "how does bert work",
      "what is a language model", "what is a large language model", "what is an llm",
      "what is self attention", "why not use bert"],
     "BERT is a transformer-based language model: a transformer uses self-attention so each token can "
     "weigh every other token in the sentence, and BERT reads text bidirectionally to build contextual "
     "word or sentence embeddings. Large language models (LLMs) like GPT use transformers to generate "
     "text. This project uses a small Sentence-BERT model only for the SBERT + SVM app model (accuracy "
     "0.9707 on the app split) and similar-news scores; the main fake-news model and this chatbot do "
     "not call a generative LLM."),

    ("concept_metrics",
     ["what is precision", "what is recall", "what is f1", "what is f1 score", "what is the f1 score",
      "what is macro f1", "what is f1 measure", "what is a confusion matrix", "what is a true positive",
      "what is a false positive", "what is roc auc", "what is mcc", "what is precision and recall",
      "what is the precision and recall", "difference between precision and recall",
      "what is the difference between precision and recall", "how do you evaluate the model",
      "how do you evaluate a model", "how to evaluate a model", "how is accuracy calculated",
      "what is accuracy and f1", "what is a false negative"],
     "Accuracy = correct predictions ÷ all predictions. Precision = of the articles flagged fake, how "
     "many really are fake. Recall = of all fake articles, how many we caught. F1 is their harmonic "
     "mean, and macro-F1 averages F1 over both classes so it is fair when classes are unbalanced. A "
     "confusion matrix counts TP, FP, FN and TN; ROC-AUC and MCC summarise overall quality. The "
     "improved model gets accuracy 0.9983 and F1 0.9981 on the paper split."),

    ("concept_testing",
     ["what is overfitting", "what is underfitting", "what is overfitting and underfitting",
      "what is cross validation", "what is k fold cross validation", "what is regularization",
      "what is bias and variance", "what is a validation set", "what is a test set",
      "what is a training set", "why split the data", "why do we need a test set",
      "what is bootstrapping", "what is bootstrap", "what is a confidence interval",
      "what is mcnemar test", "what is the mcnemar test", "what is statistical significance",
      "what is a type i error"],
     "Overfitting is when a model memorises training data (and its noise) and does worse on new data; "
     "underfitting is when it is too simple to learn the pattern. We guard against it with a held-out "
     "validation split used only for tuning, a test split touched once, balanced class weights, "
     "min_df=3 for character n-grams, and a fixed train/validation/test protocol. A 95% confidence "
     "interval (from bootstrapping) shows the range of the estimated gain, and the exact McNemar test "
     "checks whether two classifiers' errors differ significantly (ours: 113 fixed vs 4 broken, "
     "p ≈ 9.2e-29)."),

    ("concept_similarity",
     ["what is cosine similarity", "how does cosine similarity work", "what is the vector space model",
      "what is tf idf cosine", "what is cosine distance", "what is dot product similarity"],
     "Cosine similarity measures the angle between two number vectors: it is 1 when they point the same "
     "way, 0 when they are unrelated, and it ignores vector length. With TF-IDF vectors, each document "
     "or question becomes a weighted word vector and cosine gives a 0–1 similarity. It is used for "
     "'Find similar news', for ranked IR, and by this chatbot's FAQ retrieval."),

    ("concept_ir",
     ["what is information retrieval", "what is an inverted index", "how does an inverted index work",
      "what is boolean retrieval", "what is ranked retrieval", "what is ranked ir",
      "difference between boolean and ranked retrieval", "what is a query", "what is a posting list",
      "what is document retrieval"],
     "Information retrieval (IR) finds relevant documents from a collection for a query. An inverted "
     "index maps each word to the list of documents containing it, so Boolean queries like "
     "'trump AND president' are fast; ranked IR (the vector space model with TF-IDF and cosine) orders "
     "documents by relevance instead of just matching. lesson_demos/01_ir_and_recommender.py shows "
     "both on 2,000 real ISOT articles."),

    ("concept_recommender",
     ["what is a recommender system", "what is a recommendation system", "what is content based filtering",
      "what is collaborative filtering", "difference between content based and collaborative filtering",
      "how do recommender systems work", "what is cold start", "what is user user collaborative filtering",
      "what is item item collaborative filtering"],
     "A recommender system suggests items a user may like. Content-based filtering compares item "
     "descriptions (here TF-IDF / SBERT vectors of articles) with what you are reading; collaborative "
     "filtering uses patterns in many users' ratings (user-user or item-item). ISOT has no users or "
     "ratings, so the app uses content-based 'Find similar news'; "
     "lesson_demos/01_ir_and_recommender.py adds a tiny ratings table just to explain collaborative "
     "filtering."),

    ("concept_seq2seq",
     ["what is seq2seq", "what is encoder decoder", "what is an encoder decoder model",
      "what is encoder decoder architecture", "what is machine translation", "what is attention",
      "what is the context vector", "what is a bottleneck", "what is sequence to sequence",
      "what is a gru model"],
     "An encoder–decoder (seq2seq) model reads an input sequence with an encoder into a context vector, "
     "then a decoder generates an output sequence one token at a time. It is the classic "
     "machine-translation architecture; a single context vector is a bottleneck, which attention later "
     "helps fix. lesson_demos/03_encoder_decoder.py trains a tiny GRU encoder–decoder to reverse "
     "three-digit sequences (92% exact match) — a teaching demo, not a translation system."),

    ("concept_fake_news",
     ["what is fake news", "what is fake news detection", "define fake news", "fake news meaning",
      "how do you detect fake news", "can fake news be detected", "what does fake mean",
      "what does real mean", "how does fake news detection work"],
     "Fake news here means news-like articles labelled fake in the ISOT dataset (Fake.csv), as opposed "
     "to real articles (True.csv). Fake-news detection is usually framed as text classification: learn "
     "writing-style or topic cues from labelled articles and predict a label. Labels come from the "
     "dataset's sources, not an independent fact-check, so the app treats its score as a style signal — "
     "not proof that a story is false."),
]

FAQ_AR = [
    ("about",
     ["ما هو هذا المشروع", "عن ماذا المشروع", "ما هذا التطبيق", "ماذا يفعل هذا الموقع",
      "ما هي فكرة المشروع", "شرح المشروع", "ما هو المشروع", "ما هذا", "ما هذه", "ما هذا الشيء",
      "ايه ده", "ايه دا", "يعني ايه", "ده ايه", "دا ايه", "اشرح", "اشرح المشروع",
      "اشرح ببساطة", "مش فاهم", "ممكن تساعدني", "ما هو الهدف من المشروع", "ما هي فكرة التطبيق",
      "عن ماذا يتحدث المشروع", "عايز افهم المشروع"],
     "هذا تطبيق لكشف الأخبار المزيفة في مقالات إنجليزية من داتاست ISOT، معمول لمشروع مادة NLP2. "
     "تلصق مقالة إنجليزية فيقارن التطبيق أربعة موديلات — TF-IDF + Logistic Regression وLSTM "
     "وSBERT + SVM ونموذجنا المحسن Cased Character TF-IDF + SVM (الأساسي) — ليقدّر هل أسلوب الكتابة "
     "أشبه بأخبار مزيفة أم حقيقية. ويعرض أيضًا أخبارًا مشابهة وهذا المساعد. النتيجة إشارة أسلوب "
     "وليست فحص حقائق."),

    ("accuracy",
     ["ما هي الدقة", "كم دقة الموديل", "ما هي نتيجة الموديل", "ما هو الـ f1", "كيف أداء النموذج",
      "نسبة الدقة", "أفضل نتيجة", "ما هي النتائج", "الدقة"],
     "على تقسيم الورقة 60/20/20 للبيانات المنظفة: دقة 0.9983 وF1 0.9981 (13 خطأ)، مقابل F1 0.9824 "
     "(122 خطأ) لـ SVM التقليدي. في التطبيق (تقسيم زمني 70/15/15، 5,733 مقالة اختبار): دقة 0.9984 "
     "وmacro-F1 0.9961 و9 أخطاء فقط. هذه نتائج داخل ISOT وليست دقة فحص حقائق."),

    ("improvement",
     ["ما هو التحسين", "ماذا غيرتم", "ما الفرق عن الورقة", "char tfidf", "character n-gram",
      "لماذا الحروف", "ما هو النموذج المحسن", "التحسين", "ما الذي تغير"],
     "تغيير هيكلي واحد: استبدال TF-IDF للكلمات بحروف صغيرة بـ Cased Character n-gram TF-IDF (أحرف "
     "3–5 مع الحفاظ على الحالة، char_wb، lowercase=False، min_df=3، sublinear_tf=True) مع نفس عائلة "
     "Linear SVM. هذا حافظ على الحروف الكبيرة وعلامات الترقيم واللواحق. F1 ارتفع من 0.9824 إلى 0.9981 "
     "والأخطاء من 122 إلى 13."),

    ("paper",
     ["ما هي الورقة", "ما هي ورقة 2026", "عن ماذا تتحدث الورقة", "delloglio", "information sciences",
      "الورقة البحثية", "البحث", "ما هي الورقة العلمية"],
     "ورقة Dell'Oglio وBondielli وMarcelloni وPassaro (2026): An Experimental Comparison of the Most "
     "Popular Approaches to Fake News Detection، في Information Sciences "
     "(doi:10.1016/j.ins.2026.123407؛ arXiv:2603.25501). تقارن 12 طريقة على 10 داتاسات وتُظهر أن F1 "
     "العالي داخل نفس الداتا يهبط إلى حوالي 0.50 على داتا جديدة."),

    ("limitations",
     ["ما هي حدود المشروع", "ما هي العيوب", "هل يكشف الحقائق", "fact check", "لماذا لا نثق",
      "cross dataset", "داتا جديدة", "المشاكل", "ما هي limitations"],
     "النموذج يتعلم أسلوب ومصدر كتابة ISOT وليس صحة الخبر. لم نختبره على داتا خارجية، والورقة نفسها "
     "تُظهر هبوط F1 إلى حوالي 0.50 على داتا جديدة. كذلك الأرقام هنا على ISOT المنظفة فلا تُقارن مباشرة "
     "بجدول الورقة على ISOT الخام، ولم نعِد إنتاج موديلات CNN/BiLSTM/BERT/DeBERTa."),

    ("dataset",
     ["ما هي البيانات", "ما هو الداتاست", "isot", "كم عدد المقالات", "من أين البيانات", "البيانات",
      "ما هو الداتا"],
     "داتاست ISOT (Fake.csv + True.csv): 44,898 مقالة إنجليزية خام. بعد التنظيف (إزالة سطور Reuters "
     "والروابط والقوالب التي تسرّب المصدر) بقي 38,586 مقالة: 17,392 مزيفة و21,194 حقيقية."),

    ("splits",
     ["ما هو التقسيم", "كيف قسمتم البيانات", "60 20 20", "70 15 15", "train test", "validation",
      "التقسيم", "كيف قسمت البيانات"],
     "نستخدم بروتوكولين منفصلين: (1) بروتوكول الورقة: تقسيم طبقي 60/20/20 على ISOT المنظفة — 23,151 "
     "تدريب / 7,717 تحقق / 7,718 اختبار — للمقارنة البحثية. (2) بروتوكول التطبيق: تقسيم زمني 70/15/15 "
     "مع تجميع العناوين المتكررة — 27,051 / 5,802 / 5,733 — للخدمة. التحقق للضبط فقط والاختبار يُستخدم "
     "مرة واحدة."),

    ("similar_news",
     ["كيف تجد أخبار مشابهة", "المقترحات", "similar news recommender", "similar news", "الأخبار المشابهة",
      "التوصيات", "نظام التوصيه للأخبار المشابهه"],
     "خيار Find similar news يستخدم بحثًا قائمًا على المحتوى: تشابه cosine على TF-IDF (bigrams) مع "
     "Sentence-BERT إن كانت الذاكرة المؤقتة للمتجهات متاحة. وسم Real/Fake هو تسمية الداتاست، ودرجة "
     "التشابه إشارة ترتيب وليست احتمالًا. لا نستخدم Collaborative Filtering لعدم وجود مستخدمين أو "
     "تقييمات في ISOT."),

    ("run_app",
     ["كيف اشغل التطبيق", "كيف اشغل المشروع", "امر التشغيل", "python app.py", "كيف ابدا",
      "رابط التطبيق", "التشغيل", "كيف اشغل"],
     "من مجلد المشروع شغّل python app.py ثم افتح http://127.0.0.1:5057. للتجربة البسيطة شغّل "
     "python simple_paper_demo.py (حوالي دقيقتين). للاختبارات: python -m pytest tests -q."),

    ("chatbot",
     ["من انت", "ما انت", "هل انت ذكاء اصطناعي", "هل انت chatgpt", "كيف تعمل", "ما هذا الشات",
      "هل تستخدم llm", "شات", "هل انت روبوت", "عرفني بنفسك", "بتعمل ايه", "ماذا تفعل",
      "ما اسمك", "هل انت انسان", "من صنعك"],
     "أنا مساعد خفيف للمشروع من محاضرة Chatbots (NLP2): ردود قواعدية للتحيات، وبحث TF-IDF cosine في "
     "أسئلة شائعة عن المشروع، وإطار جلسة صغير يقرأ آخر نتيجة تحليل من الصفحة. لا أستخدم LLM ولا "
     "الإنترنت ولا API key. اسألني أسئلة بسيطة مثل «إيه ده؟»، أو عن الورقة والبيانات والموديلات "
     "والنتائج والفريق، أو مفاهيم السكاشن (TF-IDF، SVM، LSTM، precision/recall، overfitting، cosine "
     "similarity...) أو «اشرح آخر تحليل» — بالعربية أو الإنجليزية. وقد أخطئ؛ التفاصيل في التقرير."),

    ("course_map",
     ["ماذا تغطي المادة", "ما علاقة المشروع ب nlp2", "المحاضرات", "الفصول", "course", "chapters",
      "ما هي الفصول المغطاة", "ما الذي تغطيه الماده", "ما هي مواضيع الماده",
      "ما هي مواضيع هذا الكورس", "ما الذي درسناه في nlp2", "ما هي الماده", "ما هو كورس nlp2"],
     "يغطي المشروع الفصول 1–6: تصنيف النصوص (LR، SVM، NB، LSTM)، أنظمة التوصية (content-based)، "
     "استرجاع المعلومات والـ ranked IR (فهرس مقلوب وTF-IDF cosine)، فكرة الترجمة الآلية (عرض "
     "encoder–decoder صغير)، والمحادثات (ELIZA، بوت استرجاع، frame/slot، وهذا المساعد داخل التطبيق). "
     "الفصول 7–9 غير موجودة في المحاضرات المتاحة."),

    ("team",
     ["من عمل ماذا", "أعضاء الفريق", "توزيع الأدوار", "الفريق", "السبعة",
      "مين معاك في الفريق", "كم عدد افراد الفريق", "كم شخص في الفريق",
      "ما هو حجم الفريق", "من معك في الفريق", "كم عدد اعضاء الفريق"],
     "سبعة أدوار حسب تصويت الشعبة: شخص 1 (المعالجة المسبقة)، شخص 2 (التمثيلات)، شخصان 3–4 (موديلات "
     "RNN)، شخصان 5–6 (موديلات LSTM؛ والشخص 6 يملك الورقة والتحسين والدلالة الإحصائية)، شخص 7 (النشر "
     "والتطبيق). ترتيب العرض يتبع خط الأنابيب نفسه."),

    ("presentation",
     ["العرض التقديمي", "البوربوينت", "powerpoint", "presentation", "الشرائح", "ppt"],
     "ملف العرض النهائي هو Fake_News_Detection_NLP2_Presentation.pptx (17 شريحة، 16:9، مع ملاحظات "
     "متحدث) وبجانبه نسخة PDF. يمكن إعادة توليده بالأمر python docs/make_presentation.py."),

    ("significance",
     ["هل التحسين معنوي إحصائيا", "ما هي قيمة p", "هل النتيجة مستقرة", "الدلالة الإحصائية",
      "mcnemar", "confidence interval", "p value"],
     "نعم. على نفس مجموعة الاختبار (7,718 مقالة) الفرق في F1 هو +0.0157 مع فاصل ثقة 95% من "
     "[+0.0127, +0.0189]، واختبار McNemar الدقيق يعطي p ≈ 9.2e-29 (113 مقالة تحسنت مقابل 4 تراجعت). "
     "عبر خمس بذور تقسيم متوسط F1 هو 0.9985 ± 0.0006 مقابل 0.9817 ± 0.0018، وكل ablation أسوأ من "
     "النموذج النهائي."),

    ("why_it_works",
     ["لماذا يعمل التحسين", "لماذا تعمل character tfidf", "لماذا الحروف الكبيرة تفيد",
      "كيف يعمل التحسين", "لماذا الحروف أفضل من الكلمات"],
     "TF-IDF للكلمات يحوّل النص إلى حروف صغيرة فيفقد الحروف الكبيرة وعلامات الترقيم وشكل الكلمة. "
     "أما character 3–5-grams فتحافظ على الحالة وتقرأ أجزاء الكلمات، فتلتقط إشارات مثل 'Trump' مقابل "
     "'trump' والكلمات الكبيرة ALL-CAPS وعلامات التنصيص والتعجب واللواحق مثل -ed/-ing، وتتعامل مع "
     "الأخطاء المطبعية والكلمات غير المعروفة أفضل. المصنّف بقي Linear SVM — فقط طريقة تمثيل الميزات "
     "تغيّرت."),

    ("lesson_chatbot",
     ["كيف يتبع هذا الشات محاضرة الشات بوت", "ما هي محاضرة chatbots", "شرح محاضرة الشات بوت",
      "كيف يعمل الشات في المشروع", "eliza", "retrieval", "frame slot", "درس الشات بوت"],
     "المساعد داخل التطبيق يطبّق أفكار محاضرة Chatbots (NLP2): (1) ردود قواعدية بأسلوب ELIZA "
     "للتحيات والأسئلة البسيطة، (2) بوت استرجاع يقارن سؤالك بأسئلة المشروع عبر TF-IDF cosine، "
     "(3) إطار صغير frame/slot يحفظ موضوع المحادثة (topic) في الـ session ليفهم أسئلة المتابعة مثل "
     "«لماذا؟» و«المزيد». الملف المستقل lesson_demos/02_chatbot.py يعرض الأفكار الثلاثة نفسها على "
     "9 أسئلة، وهذا المساعد يوسّعها بأسئلة أكثر ودعم العربية وآخر نتيجة تحليل."),

    ("session",
     ["ماذا تتذكر في هذه الجلسة", "ما هي ذاكرة الجلسة", "هل تتذكر محادثتنا", "ما هو session state"],
     "يحتفظ هذا الشات بإطار صغير في جلسة المتصفح: آخر موضوع تمت مطابقته، وعدد الأدوار، وآخر نتيجة "
     "تحليل من الصفحة. لا يُحفظ شيء في قاعدة بيانات على السيرفر."),

    # --- Project questions that existed in English only ---
    ("how_to_use",
     ["كيف استخدم التطبيق", "ازاي استخدم الموقع", "كيف احلل مقال", "ماذا اضغط", "ما هي الازرار",
      "كيف ابدا استخدام الموقع", "كيف اعرض النتيجة", "طريقة استخدام التطبيق"],
     "الصق عنوانًا ونص مقال إنجليزي (أو اضغط «Load random test article») ثم اضغط «Analyze article». "
     "ستحصل على ختم Real/Fake، واحتمالات لكل موديل، وتحذير إن اختلفت الموديلات، وأهم الكلمات أو حروف "
     "3–5 التي أثرت في الموديلات الخطية. زر «Find similar news» يعرض خمس مقالات قريبة من الداتاست، "
     "والشات يفتح من الزر الأزرق الدائري أسفل يمين الصفحة."),

    ("cleaning",
     ["ما هو data leakage", "لماذا نظفتم البيانات", "كيف تنظفون البيانات", "ما هو تسريب البيانات",
      "لماذا حذفتم reuters", "ما هو تسريب التسميات", "لماذا تنظف البيانات"],
     "ISOT الخام «سهل جدًا»: المقالات الحقيقية تحمل غالبًا سطور Reuters والمزيفة تحمل قوالب مواقع "
     "مختلفة، فيتعلم الموديل المصدر بدل الأسلوب. التنظيف يزيل هذه الآثار (الروابط، Reuters، "
     "«Featured image»، والقوالب)، والعناوين المتكررة تبقى في تقسيم واحد. النتيجة 38,586 مقالة أنظف "
     "وأعدل، لكن أرقامنا المطلقة لا تُقارن مباشرة بجدول الورقة على ISOT الخام."),

    ("replication",
     ["ماذا نسختم من الورقة", "ما هي نتائج خطوط الاساس", "ما هي نتيجة logistic regression",
      "ما هي نتيجة naive bayes", "ما هي نتيجة svm الاساسي", "ما هو خط الاساس", "كيف نسختم الورقة"],
     "نسخنا خطوط الأساس الكلاسيكية للورقة على ISOT المنظفة بتقسيم الورقة الطبقي 60/20/20: "
     "TF-IDF + Logistic Regression (F1 0.9823)، وTF-IDF + Linear SVM (F1 0.9824 ودقة 0.9842 و122 "
     "خطأ)، وMultinomial Naive Bayes (F1 0.9260). لم نعد إنتاج موديلات CNN أو BiLSTM أو BERT أو "
     "DeBERTa ولا الداتاسات التسعة الأخرى."),

    ("primary_model",
     ["اي موديل يستخدم التطبيق", "ما هو الموديل الاساسي", "ما هو افضل موديل", "كم عدد الموديلات في التطبيق",
      "اي موديل اثق به", "ما هو النموذج الاساسي", "ما هي الموديلات الموجودة"],
     "يحمّل التطبيق أربعة موديلات: LSTM، وTF-IDF + Logistic Regression، وSBERT + SVM، ونموذجنا المحسن "
     "cased character TF-IDF + SVM. يختار الموديل الأساسي حسب validation macro-F1، وهو حاليًا النموذج "
     "المحسن. وعند اختلاف الموديلات تعرض الصفحة تحذيرًا، وكل النتائج إشارة أسلوب."),

    ("explanations",
     ["ماذا تعني اهم الكلمات", "كيف تشرح التنبؤ", "لماذا توقع الموديل fake", "ما هي اهمية الخصائص",
      "ماذا تعني الـ chips", "كيف يشرح التطبيق النتيجة", "ما معني الكلمات المؤثرة"],
     "يعرض التطبيق الخصائص ذات أكبر مساهمة موجبة أو سالبة (قيمة الخصيصة × وزن الموديل) للموديلات "
     "الخطية. الكلمات أو الـ n-grams ذات القيمة الموجبة دفعت نحو fake والسالبة نحو real. هي أدلة "
     "استخدمها الموديل وليست إثباتًا: كلمة مثل «Trump» قد تدفع نحو fake لمجرد أنها ظهرت أكثر في "
     "مقالات fake في التدريب."),

    ("labels",
     ["كيف تم وسم المقالات", "ما معني fake و real", "من وضع التسميات", "هل التسميات مفحوصه",
      "ما معني label 1", "مصدر التسميات"],
     "تسميات ISOT تأتي من الداتاست الأصلي: مقالات Fake.csv تسميتها 1 والمقالات الحقيقية True.csv "
     "تسميتها 0، ونحوّلها إلى 1 = fake و0 = real. تعكس مصدر الداتاست ولا تمثل فحص حقائق مستقلًا "
     "لكل مقالة."),

    ("deep_learning",
     ["لماذا لم تستخدموا bert", "هل استخدمتم transformers", "هل يوجد llm في المشروع",
      "لماذا لا تستخدمون شبكه عصبيه", "هل اعدتم انتاج bert", "هل استخدمتم deep learning",
      "لماذا لم تستخدموا deberta"],
     "أبقينا المشروع صغيرًا وقابلًا للشرح: خطوط TF-IDF الخطية الكلاسيكية تعطي مقارنة قبل/بعد نظيفة، "
     "والتحسين يغير تمثيل الخصائص فقط. لم نعد إنتاج موديلات CNN أو BiLSTM أو BERT أو DeBERTa من "
     "الورقة ولم نبنِ LLM توليديًا. الـ LSTM وSBERT + SVM في التطبيق موديلان منفصلان مدربان من الصفر."),

    ("remaining_errors",
     ["ما هي الاخطاء المتبقيه", "هل الموديل كامل", "هل يخطئ الموديل", "ما هي الخطوات القادمه",
      "لماذا ليس 100%", "ما هي الاخطاء الـ 13", "future work"],
     "النموذج المحسن ما زال يخطئ في 13 مقالة من 7,718 مقالة اختبار في بروتوكول الورقة (و9 من 5,733 "
     "في تقسيم التطبيق). لم نجرِ تحليلًا نوعيًا كاملًا للأخطاء بعد؛ فحص تلك الأخطاء وتجربة داتاست "
     "ثانية هما الخطوتان التاليتان بصدق."),

    ("sbert",
     ["ما هو sbert", "ما هو sentence bert", "كيف يعمل sbert", "ما هو sbert svm",
      "ما هو sentence bert المستخدم", "ما هي sbert"],
     "Sentence-BERT (all-MiniLM-L6-v2) يحول النص إلى embedding كثيف، فتصبح المقالات المتشابهة "
     "دلاليًا قريبة في الفضاء المتجهي. في التطبيق يشغل SBERT + SVM (دقة 0.9707 وmacro-F1 0.9269 على "
     "تقسيم التطبيق) ويضيف درجات تشابه دلالي إلى «أخبار مشابهة» عند توفر ذاكرة المتجهات المؤقتة."),

    ("threshold",
     ["ما هو threshold", "ما هي عتبه القرار", "كيف تختارون العتبه", "ما هو 0.47",
      "ما هي الـ threshold", "لماذا العتبه 0.47"],
     "النموذج المحسن char TF-IDF + SVM يستخدم عتبة قرار مضبوطة على التحقق = 0.47 (C=4 و"
     "class_weight='balanced'): إذا كان P(fake) ≥ 0.47 فالتصنيف fake. بقية الموديلات لها عتباتها "
     "(مثل 0.65 لـ TF-IDF + Logistic Regression و0.80 لـ LSTM)، والتطبيق يقارن درجة كل موديل بعتبته "
     "بدل افتراض 0.5."),

    ("app_models",
     ["ما هي دقه lstm", "كم دقه logistic regression", "كم دقه sbert svm", "قارن الموديلات الاربعه",
      "ما هي درجات الموديلات", "ما هي دقه الموديلات", "نتائج الموديلات في التطبيق"],
     "على تقسيم التطبيق الزمني 70/15/15 (5,733 مقالة): TF-IDF + Logistic Regression دقة 0.9918 "
     "وmacro-F1 0.9795؛ LSTM دقة 0.9838 وmacro-F1 0.9596؛ SBERT + SVM دقة 0.9707 وmacro-F1 0.9269؛ "
     "ونموذجنا المحسن cased character TF-IDF + SVM دقة 0.9984 وmacro-F1 0.9961 و9 أخطاء. التطبيق "
     "يختار الأساسي حسب validation macro-F1."),

    ("language",
     ["هل يعمل على العربيه", "هل يدعم العربيه", "ما هي اللغات المدعومه", "هل الداتاست انجليزيه فقط",
      "هل احلل مقال عربي", "هل يدعم اللغه العربيه", "هل يعمل على لغات اخري"],
     "موديلات كشف الأخبار مدربة ومقيّمة على مقالات ISOT الإنجليزية فقط، لذا ليست مجربة على العربية أو "
     "غيرها. مساعد المحادثة نفسه يفهم أسئلة عربية شائعة، لكن المصنف إنجليزي فقط."),

    ("calibration",
     ["ما معني احتمال معاير", "ما هو calibration", "ما هو temperature scaling", "لماذا الاحتمالات معايره",
      "ما هو الاحتمال المعاير", "ما هي المعايرة"],
     "الاحتمال المعاير (calibrated probability) يُضبط على بيانات التحقق (مثل temperature scaling "
     "لـ LSTM) ليكون أقرب إلى الثقة الحقيقية من الدرجة الخام. التطبيق يقارن P(fake) لكل موديل بعتبته "
     "المضبوطة على التحقق، ويعرض تحذير عدم الاتفاق، ويظل يسمي الناتج إشارة أسلوب لا إثباتًا."),

    ("chat_help",
     ["كيف امسح الشات", "كيف اغلق الشات", "كيف افتح الشات", "اين الشات", "كيف استخدم الشات",
      "شات جديد", "كيف ارسل رساله", "اين زر الشات", "كيف اعيد المحادثه"],
     "اضغط الزر الأزرق الدائري أسفل يمين الصفحة (أو الفقاعة الصغيرة بجانبه) فتظهر نافذة المحادثة "
     "فوقه مباشرة. اكتب سؤالك واضغط Enter (وShift+Enter لسطر جديد). أيقونة التحديث في رأس المحادثة "
     "تبدأ محادثة جديدة (تمسح الرسائل وحالة الجلسة)؛ وزر X أو Escape يغلق النافذة. المحادثة محفوظة "
     "في ذاكرة هذا التبويب فقط وتُرسل إلى تطبيق Flask المحلي."),

    ("tests",
     ["هل هناك اختبارات", "كيف اشغل الاختبارات", "ماذا تغطي الاختبارات", "pytest",
      "هل المشروع مختبر", "اختبارات المشروع"],
     "نعم. pytest يغطي التنظيف والترميز والتقسيم الزمني المجمع بالعنوان وفحوص تسريب البيانات ونقاط "
     "Flask (بما فيها /api/chat والأخبار المشابهة) وتدفق تدريب وتشغيل النموذج المحسن. شغل "
     "python -m pytest tests -q."),

    # --- Section / lecture concepts in Arabic ---
    ("concept_ml",
     ["ما هو الذكاء الاصطناعي", "ما هو الـ ai", "ما هو تعلم الآله", "ما هو machine learning",
      "ما هو التعلم العميق", "ما هو supervised learning", "ما هو التعلم الخاضع للاشراف",
      "ما الفرق بين الذكاء الاصطناعي وتعلم الآله", "ما هو النموذج", "ما هو التدريب"],
     "الذكاء الاصطناعي (AI) فكرة عامة لجعل الآلة تؤدي مهام تحتاج ذكاءً. تعلم الآلة (ML) جزء منه "
     "يتعلم الأنماط من البيانات بدل قواعد مكتوبة يدويًا، والتعلم العميق يستخدم شبكات عصبية متعددة "
     "الطبقات. مشروعنا تعلم خاضع للإشراف: الموديلات تتعلم من مقالات ISOT الموسومة fake/real ثم "
     "تتنبأ بمقالة جديدة. أما الشات فهي قواعد + استرجاع وليست LLM."),

    ("concept_nlp",
     ["ما هو nlp", "ما هو معالجه اللغه الطبيعيه", "ما هي معالجه اللغات الطبيعيه", "ما معني nlp",
      "ما هو الـ nlp", "اشرح nlp", "لماذا nlp صعب"],
     "NLP (معالجة اللغات الطبيعية) مجال يجعل الحاسب يتعامل مع النصوص والكلام البشري: تصنيف المقالات، "
     "الاسترجاع، الترجمة، والمحادثة. مشروع NLP2 يطبقها في كشف الأخبار المزيفة (تصنيف نصوص)، مع "
     "استرجاع وترتيب، وعرض encoder–decoder، ومساعد محادثة صغير بالقواعد والاسترجاع."),

    ("concept_text_classification",
     ["ما هو تصنيف النصوص", "ما هو text classification", "ما هو تصنيف المستندات", "كيف يصنف النص",
      "ما هو تحليل المشاعر", "ما هو كشف البريد المزعج", "ما هو classifier"],
     "تصنيف النصوص هو إعطاء النص تسمية من فئة محددة. الموديل الخاضع للإشراف يتدرب على أمثلة موسومة، "
     "يحول النص إلى خصائص (هنا أوزان TF-IDF)، يتعلم أي الخصائص تدل على كل فئة، ثم يتنبأ على نص جديد. "
     "مشروعنا يصنف المقالات الإنجليزية fake أو real؛ تحليل المشاعر وكشف البريد المزعج نفس الفكرة "
     "بتسميات مختلفة."),

    ("concept_features",
     ["ما هي الخصائص", "ما هو استخراج الخصائص", "ما هو feature extraction", "ما هو bag of words",
      "ما هو n gram", "ما هو bigram", "ما هو character n gram", "ما هي الخصائص الرقميه", "ما هو unigram"],
     "استخراج الخصائص يحول النص الخام إلى أرقام يفهمها الموديل. bag of words يعد الكلمات؛ n-gram "
     "قطعة من n عنصرًا (unigram كلمة، bigram كلمتان، character 3–5-grams من 3 إلى 5 حروف داخل "
     "الكلمة)، وTF-IDF يزنها. الأساس هنا كلمات ثنائية، والتحسين يستخدم حروفًا 3–5 مع الحفاظ على حالة "
     "الأحرف."),

    ("concept_preprocessing",
     ["ما هي المعالجه المسبقه", "ما هو preprocessing", "ما هي tokenization", "ما هو stemming",
      "ما هو lemmatization", "ما هي stop words", "لماذا ننظف النص", "ما هي ازاله كلمات التوقف"],
     "المعالجة المسبقة تنظف النص قبل بناء الخصائص: توحيد الحروف، التقطيع (tokenization) إلى كلمات أو "
     "n-grams، إزالة كلمات التوقف والضوضاء، والتجذيع stemming أو الرد إلى أصل الكلمة lemmatization. "
     "هنا TF-IDF يستخدم unigrams وbigrams مع إزالة كلمات التوقف الإنجليزية، والتحسين يتخلى عن التصغير "
     "ويقرأ حروفًا 3–5 تحافظ على الحالة، إضافة إلى تنظيف البيانات من تسريبات المصدر."),

    ("concept_tfidf",
     ["ما هو tf-idf", "ما هو tfidf", "ما هو tf idf", "ما معني tf-idf", "اشرح tf-idf",
      "لماذا نستخدم tf-idf", "ما هو الـ tfidf", "ما معني tf idf"],
     "TF-IDF يعطي كل كلمة (أو n-gram) وزنًا = تكرارها في المقالة (TF) مضروبًا في ندرتها بين كل "
     "المقالات (IDF)، فالكلمات الشائعة وزنها منخفض والكلمات المميزة وزنها مرتفع. الأساس يحول المقالة "
     "إلى unigrams وbigrams موزونة، والتحسين يفعل الشيء نفسه لحروف 3–5 تحافظ على الحالة، ونفس الفكرة "
     "تستخدم في الترتيب وبحث الأسئلة الشائعة."),

    ("concept_svm",
     ["ما هو svm", "ما هو الـ svm", "ما هو support vector machine", "ما هو linear svm", "اشرح svm",
      "كيف يعمل svm", "ما معني svm"],
     "Support Vector Machine (SVM) مصنف خاضع للإشراف يبحث عن الحد الفاصل بأكبر هامش بين الفئتين. مع "
     "خصائص النصوص يتعلم Linear SVM وزنًا لكل كلمة أو n-gram ويجمعها ليختار fake أو real، "
     "وclass_weight='balanced' يعوض عدم توازن الفئات. نموذجنا الأساسي Linear SVM حول التحسين الوحيد: "
     "كلمات TF-IDF → F1 0.9824، وحروف 3–5 مع الحالة → F1 0.9981."),

    ("concept_logreg",
     ["ما هو logistic regression", "ما هو الانحدار اللوجستي", "اشرح logistic regression",
      "كيف يعمل logistic regression", "ما هي داله sigmoid"],
     "Logistic Regression مصنف خطي يحول مجموعًا موزونًا للخصائص إلى احتمال عبر دالة sigmoid ثم يقرر "
     "الفئة بعتبة. سريع وقابل للتفسير. في المشروع TF-IDF + Logistic Regression أحد خطوط الأساس "
     "المنسوخة من الورقة (F1 0.9823 على تقسيم الورقة، ودقة 0.9918 على تقسيم التطبيق) وأحد الموديلات "
     "الأربعة في التطبيق."),

    ("concept_nb",
     ["ما هو naive bayes", "ما هو naive bayes classifier", "ما هو multinomial naive bayes",
      "اشرح naive bayes", "ما هي مبرهنه بايز"],
     "Multinomial Naive Bayes مصنف احتمالي يعد تكرار كل كلمة في كل فئة ويطبق مبرهنة Bayes بافتراض "
     "«ساذج» أن الكلمات مستقلة عن بعضها داخل الفئة. سريع جدًا وهو خط أساس كلاسيكي في تصنيف النصوص. "
     "نسخناه على خصائص TF-IDF فحصل على F1 0.9260 على تقسيم الورقة، وهو أضعف خطوط الأساس الكلاسيكية."),

    ("concept_lstm",
     ["ما هو lstm", "ما هو الـ lstm", "ما هو long short term memory", "اشرح lstm", "كيف يعمل lstm",
      "ما هي بوابات lstm", "ما معني lstm"],
     "LSTM (Long Short-Term Memory) شبكة عصبية متكررة مصممة للاحتفاظ بالمعلومة عبر تسلسلات طويلة. "
     "ثلاث بوابات (input وforget وoutput) تحدد ما يُخزن وما يُحذف وما يظهر في خلية الحالة، وهذا "
     "يساعد في النصوص الطويلة. في التطبيق يُدرَّب LSTM من الصفر على تسلسلات الكلمات (دقة 0.9838 "
     "وmacro-F1 0.9596 على تقسيم التطبيق)، ولم نعد إنتاج BiLSTM الخاص بالورقة."),

    ("concept_rnn",
     ["ما هو rnn", "ما هي الشبكه العصبيه المتكرره", "ما هو recurrent neural network", "اشرح rnn",
      "ما هو gru", "ما هو hidden state", "ما الفرق بين rnn و lstm", "ما هو الـ gru"],
     "الشبكة العصبية المتكررة (RNN) تعالج التسلسل خطوة بخطوة وتنقل حالة مخفية (hidden state) من كلمة "
     "إلى التالية، لذلك يهم الترتيب. RNN البسيطة تنسى السياق البعيد، بينما GRU وLSTM تضيف بوابات "
     "للاحتفاظ بالمعلومة. LSTM في التطبيق نوع من RNN، وعرض encoder–decoder الصغير يستخدم GRU."),

    ("concept_embedding",
     ["ما هو الـ embedding", "ما هي embeddings", "ما هو word embedding", "ما هو word2vec",
      "ما هو glove", "ما هو fasttext", "ما هي المتجهات", "ما هو embedding", "ما هو تمثيل الكلمات"],
     "الـ embedding متجه كثيف من الأرقام يمثل كلمة أو جملة كاملة بحيث تقترب المعاني المتشابهة. "
     "Word2Vec وGloVe وFastText تتعلم متجهات الكلمات من السياق، وSentence-BERT (SBERT) يشفر جملة "
     "كاملة. مشروعنا يستخدم TF-IDF في موديلات كشف الأخبار الأساسية، وSBERT في موديل SBERT + SVM وفي "
     "درجات التشابه الدلالي للأخبار المشابهة، وTF-IDF cosine في بحث الشات."),

    ("concept_metrics",
     ["ما معني الدقه", "ما هو الـ precision", "ما هو الـ recall", "ما هو f1", "ما هو f1 score",
      "ما هو macro f1", "ما هو confusion matrix", "ما الفرق بين precision و recall",
      "ما هو الـ mcc", "ما هو roc auc", "ما هو f1 score", "كيف نحسب الدقه", "ما هو accuracy f1"],
     "الدقة Accuracy = عدد التوقعات الصحيحة ÷ كل التوقعات. Precision = من المقالات التي قال عنها "
     "الموديل إنها مزيفة، كم واحدة مزيفة فعلًا. Recall = من كل المقالات المزيفة، كم واحدة اكتشفها. "
     "F1 هو المتوسط التوافقي بينهما، وmacro-F1 متوسط F1 للفئتين فيكون عادلًا مع عدم توازن الفئات. "
     "Confusion matrix يعد TP وFP وFN وTN، وROC-AUC وMCC ملخصان إضافيان للأداء. نموذجنا المحسن: دقة "
     "0.9983 وF1 0.9981 على تقسيم الورقة."),

    ("concept_testing",
     ["ما هو overfitting", "ما هو overfitting و underfitting", "ما هي cross validation",
      "ما هو regularization", "ما هو validation set", "ما هو test set", "لماذا نقسم البيانات",
      "ما هو confidence interval", "ما هو mcnemar test", "ما هو الـ bootstrap", "ما هي الدلاله الاحصائيه",
      "ما هو underfitting", "ما هو training set"],
     "Overfitting أن يحفظ الموديل بيانات التدريب (وضجيجها) فيضعف على بيانات جديدة، وunderfitting أن "
     "يكون أبسط من أن يتعلم النمط. نتجنب ذلك بمجموعة تحقق نضبط عليها فقط، ومجموعة اختبار تُستخدم مرة "
     "واحدة، وclass_weight متوازن، وmin_df=3، وبروتوكول تقسيم ثابت. فاصل الثقة 95% (من bootstrapping) "
     "يبين مدى تقدير الفرق، واختبار McNemar الدقيق يقارن أخطاء مصنفين (نتيجتنا: 113 مقالة تحسنت مقابل "
     "4 تراجعت، p ≈ 9.2e-29)."),

    ("concept_similarity",
     ["ما هو cosine similarity", "ما هو التشابه الجيبي", "ما هو vector space model",
      "كيف يعمل cosine similarity", "ما هو التشابه بين المتجهات"],
     "Cosine similarity يقيس الزاوية بين متجهين رقميين: يساوي 1 إذا اتجها نفس الاتجاه، و0 إذا كانا "
     "غير مرتبطين، ولا يتأثر بطول المتجه. مع متجهات TF-IDF تتحول كل مقالة أو سؤال إلى متجه موزون "
     "ويعطي cosine تشابهًا من 0 إلى 1. نستخدمه في «أخبار مشابهة» وفي الترتيب وبحث الشات عن الأسئلة "
     "الشائعة."),

    ("concept_ir",
     ["ما هو information retrieval", "ما هو استرجاع المعلومات", "ما هو inverted index",
      "ما هو الفهرس المقلوب", "ما هو boolean retrieval", "ما هو ranked retrieval",
      "ما الفرق بين boolean و ranked retrieval", "ما هي posting list"],
     "استرجاع المعلومات (IR) يجد المستندات المرتبطة بمُدخل بحث في مجموعة. الفهرس المقلوب (inverted "
     "index) يربط كل كلمة بقائمة المستندات التي تحتويها، فتصبح استعلامات Boolean مثل «trump AND "
     "president» سريعة؛ أما ranked IR (نموذج الفضاء المتجهي مع TF-IDF وcosine) فيرتب المستندات حسب "
     "الصلة بدل مجرد المطابقة. ملف lesson_demos/01_ir_and_recommender.py يعرض الاثنين على 2,000 مقالة "
     "ISOT حقيقية."),

    ("concept_recommender",
     ["ما هو recommender system", "ما هو نظام التوصيه", "ما هو content based filtering",
      "ما هو collaborative filtering", "ما الفرق بين content based و collaborative filtering",
      "كيف تعمل انظمه التوصيه", "ما هي مشكله البدايه البارده"],
     "نظام التوصية يقترح عناصر قد تعجب المستخدم. Content-based filtering يقارن وصف العنصر (هنا متجهات "
     "TF-IDF/SBERT للمقالات) بما يقرأه المستخدم، أما Collaborative filtering فيستخدم أنماط تقييمات "
     "مستخدمين كثيرين (user-user أو item-item). داتاست ISOT ليس فيها مستخدمون ولا تقييمات، لذا "
     "التطبيق يستخدم «أخبار مشابهة» قائمة على المحتوى؛ وملف lesson_demos/01_ir_and_recommender.py "
     "يضيف جدول تقييمات صغيرًا لشرح collaborative filtering فقط."),

    ("concept_seq2seq",
     ["ما هو seq2seq", "ما هو encoder decoder", "ما هو الـ encoder decoder", "ما هي الترجمه الآليه",
      "ما هو machine translation", "ما هو attention", "ما هو context vector", "ما هو seq2seq model",
      "ما هو الـ attention"],
     "نموذج encoder–decoder (seq2seq) يقرأ تسلسل الإدخال بمشفّر (encoder) إلى متجه سياق (context "
     "vector)، ثم يولّد المفكك (decoder) تسلسل الإخراج رمزًا بعد رمز. هذه البنية الكلاسيكية للترجمة "
     "الآلية؛ ومتجه السياق الواحد عنق زجاجة يساعد attention في معالجته لاحقًا. ملف "
     "lesson_demos/03_encoder_decoder.py يدرب GRU صغيرًا لعكس تسلسل ثلاثة أرقام (92% تطابق تام) — "
     "عرض تعليمي وليس نظام ترجمة."),

    ("concept_fake_news",
     ["ما هو fake news", "ما هي الاخبار المزيفه", "ما معني fake news", "كيف نكشف الاخبار المزيفه",
      "ما هو fake news detection", "ما معني مزيف", "ما معني حقيقي", "كيف يعمل كشف الاخبار المزيفه"],
     "«الأخبار المزيفة» هنا تعني المقالات الشبيهة بالأخبار الموسومة fake في داتاست ISOT (Fake.csv) "
     "مقابل المقالات الحقيقية (True.csv). كشف الأخبار المزيفة يُصاغ عادة كتصنيف نصوص: يتعلم الموديل "
     "إشارات أسلوب أو موضوع من مقالات موسومة ثم يتنبأ بالتسمية. التسميات مصدرها الداتاست نفسه وليست "
     "فحص حقائق مستقلًا، لذلك التطبيق يعرض النتيجة كإشارة أسلوب وليست إثباتًا لكذب الخبر."),
]

DEFAULT_SUGGESTIONS = {
    "en": ["What is this project?", "What is TF-IDF?", "How accurate is the model?",
           "Explain my last analysis"],
    "ar": ["ما هو هذا المشروع؟", "ما هو TF-IDF؟", "ما هي الدقة؟", "اشرح آخر تحليل"],
}

FOLLOW_UPS = {
    "en": {
        "improvement": ["Why does character TF-IDF work?", "Is the gain statistically significant?",
                        "What is the 2026 paper?"],
        "accuracy": ["Is the gain statistically significant?", "What are the limitations?",
                     "What is the 2026 paper?"],
        "significance": ["What are the limitations?", "What are the remaining errors?",
                         "How accurate is the model?"],
        "paper": ["What did you replicate from the paper?", "What is your improvement?",
                  "What are the limitations?"],
        "replication": ["What is your improvement?", "How accurate is the model?",
                        "What is the 2026 paper?"],
        "limitations": ["What are the remaining errors?", "How does the project cover NLP2?",
                        "What is your improvement?"],
        "chatbot": ["What is this project?", "How accurate is the model?", "Who are you?"],
        "concept_tfidf": ["What is your improvement?", "Why does character TF-IDF work?",
                          "How accurate is the model?"],
        "concept_svm": ["What is your improvement?", "How accurate is the model?",
                        "What are the limitations?"],
        "concept_metrics": ["How accurate is the model?", "What are the limitations?",
                            "What is the 2026 paper?"],
        "concept_fake_news": ["How accurate is the model?", "What are the limitations?",
                              "What is the 2026 paper?"],
    },
    "ar": {
        "improvement": ["لماذا تعمل character TF-IDF؟", "هل التحسين معنوي إحصائيا؟", "ما هي الورقة؟"],
        "accuracy": ["هل التحسين معنوي إحصائيا؟", "ما هي حدود المشروع؟", "ما هي الورقة؟"],
        "significance": ["ما هي حدود المشروع؟", "ما هي الدقة؟", "ما هو التحسين؟"],
        "paper": ["ما هو التحسين؟", "ما هي الدقة؟", "ما هي حدود المشروع؟"],
        "concept_tfidf": ["ما هو التحسين؟", "لماذا تعمل character TF-IDF؟", "ما هي الدقة؟"],
        "concept_svm": ["ما هو التحسين؟", "ما هي الدقة؟", "ما هي حدود المشروع؟"],
        "concept_metrics": ["ما هي الدقة؟", "ما هي حدود المشروع؟", "ما هي الورقة؟"],
        "concept_fake_news": ["ما هي الدقة؟", "ما هي حدود المشروع؟", "ما هي الورقة؟"],
    },
}

# Greetings / thanks / goodbye / "how are you" (matched only when the whole message is small talk)
SMALL_TALK = {
    "en": {
        "greeting": {
            "hello", "hi", "hey", "hi there", "hey there", "hello there", "yo", "howdy", "good morning",
            "good afternoon", "good evening", "greetings",
        },
        "how_are_you": {"how are you", "how are you doing", "how is it going", "how s it going",
                        "whats up", "what s up"},
        "thanks": {"thanks", "thank you", "thanks a lot", "thank you so much", "thx", "great thanks"},
        "bye": {"bye", "goodbye", "see you", "see ya", "good night", "later"},
    },
    "ar": {
        "greeting": {"مرحبا", "اهلا", "هلا", "السلام عليكم", "صباح الخير", "مساء الخير", "هاي"},
        "how_are_you": {"كيف حالك", "كيفك", "شو اخبارك", "ايش اخبارك", "كيف الحال", "عامل ايه"},
        "thanks": {"شكرا", "شكرا جزيلا", "مشكور", "تسلم", "يعطيك العافيه"},
        "bye": {"مع السلامه", "وداعا", "الي اللقاء", "باي", "تصبح علي خير"},
    },
}

SMALL_TALK_REPLIES = {
    "en": {
        "greeting": "Hello! Ask me anything about the project, the 2026 paper, the dataset, the results, "
                    "or your latest analysis.",
        "how_are_you": "I'm running locally and ready to help! Ask me about the project, the lecture "
                       "demos, the results, or your latest analysis.",
        "thanks": "You're welcome! Anything else you'd like to know about the project?",
        "bye": "Goodbye! Good luck with your NLP2 presentation.",
    },
    "ar": {
        "greeting": "أهلًا! اسألني عن المشروع، ورقة 2026، البيانات، النتائج، أو آخر تحليل أجريته.",
        "how_are_you": "أنا بخير، شكرًا! اسألني عن المشروع أو الدروس أو النتائج أو آخر تحليل.",
        "thanks": "العفو! هل تحب أن تعرف شيئًا آخر عن المشروع؟",
        "bye": "مع السلامة! بالتوفيق في عرض NLP2.",
    },
}

# Very short questions made only of stop words (so TF-IDF content words are empty).
# Each pattern runs on the normalised, punctuation-free message.
_DIRECT_INTENTS = [
    (re.compile(r"^(?:who|what) are you(?: exactly| really)?$"), "chatbot"),
    (re.compile(r"^what can you do(?: here| for me| in this app)?$"), "about"),
    (re.compile(r"^what can i ask(?: you)?(?: here)?$"), "chatbot"),
    (re.compile(r"^how do you work$"), "chatbot"),
    (re.compile(r"^what do you do(?: here)?$"), "chatbot"),
    (re.compile(r"^what is (?:this|that|it|this thing|all this)"
                r"(?: (?:app|site|page|website|project|assistant|bot|chatbot))?$"), "about"),
    (re.compile(r"^what does (?:this|it)(?: (?:app|site|page|website|project|assistant|bot|chatbot))? do$"), "about"),
    (re.compile(r"^what is (?:the )?(?:idea|goal|objective|purpose|point|problem)"
                r"(?: (?:of|behind) (?:this|the) (?:project|app|website|site))?$"), "about"),
    (re.compile(r"^tell me something(?: about (?:the project|this))?$"), "about"),
    (re.compile(r"^(?:i do not understand(?: it| this)?|i do not get it|i am confused|confused|no idea)$"), "about"),
    # Arabic short questions (normalised: إ→ا, ة→ه, ى→ي)
    (re.compile(r"^(?:ما (?:هذا|هذه|هو|هي)(?: (?:الشي|الشيء|التطبيق|الموقع|الصفحه|المشروع|البوت|المساعد))?"
                r"|(?:ايه|ايوه) (?:ده|دا|دي)|(?:ده|دا|دي) (?:ايه|اي)|يعني (?:ايه|اي)"
                r"|(?:انا )?مش فاهم(?:ه)?|مش فهمت|مش عارف(?:ه)?|اشرح(?: (?:لي|المشروع|ببساطه|بسيط))?"
                r"|وضح(?:لي)?|ممكن تساعدني|محتاج مساعده|ما هو الهدف من المشروع)$"), "about"),
    (re.compile(r"^(?:من (?:انت|انتي)|ما (?:انت|انتي)|عرفني بنفسك|بتعمل (?:ايه|اي)|ماذا تفعل"
                r"|هل انت (?:روبوت|انسان|chatgpt|ذكاء اصطناعي|بوت|شات بوت))$"), "chatbot"),
]

# Leading greeting that can be stripped from a real question ("hi, how accurate is it?")
_LEADING_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|greetings|مرحبا|اهلا|هلا|السلام عليكم|صباح الخير|مساء الخير)"
    r"[\s,،!.:\-]+(.+)$",
    re.IGNORECASE,
)

# Questions about the last analysis shown on the page (answered from the context layer)
_CONTEXT_EXPLICIT_EN = re.compile(
    r"\b(?:last|latest|previous|my)\s+(?:analysis|result|verdict|prediction|score)\b"
    r"|\b(?:explain|describe|summarize|interpret)\s+(?:the\s+|my\s+|that\s+|this\s+)?"
    r"(?:result|verdict|analysis|prediction|score)\b",
    re.IGNORECASE,
)
_CONTEXT_RE_EN = re.compile(
    _CONTEXT_EXPLICIT_EN.pattern +
    r"|\bexplain\s+(?:it|that|this)\s*[?.!]*$"
    r"|\bwhat\s+(?:did|does|was)\s+(?:it|the\s+(?:model|result|app|analysis))\s+"
    r"(?:say|predict|conclude|decide|choose|label)\b"
    r"|\bwhy\s+(?:did|does|was)\s+(?:it|the\s+(?:model|result|article))\s+"
    r"(?:say|predict|label|flag|classif|choose)\b"
    r"|\bwas\s+(?:it|the\s+article|the\s+result)\s+(?:fake|real)\b",
    re.IGNORECASE,
)
_CONTEXT_EXPLICIT_AR = re.compile(
    r"(?:اخر|السابق)\s*(?:تحليل|نتيجه|توقع)"
    r"|نتيجتي|نتيجه التحليل|التحليل الاخير|توقعي|الحكم السابق"
    r"|اشرح\s*(?:النتيجه|التحليل|التوقع|الحكم|النتيجه الاخيره)"
)
_CONTEXT_RE_AR = re.compile(
    _CONTEXT_EXPLICIT_AR.pattern +
    r"|(?:لماذا|ليه)\s*(?:قال|يقول|طلع|اختار|اعطي)"
    r"|ما\s*(?:قال|يقول)\s*(?:التحليل|الموديل|النموذج|التطبيق)"
    r"|هل\s*(?:هو|هي|المقال|الخبر)\s*(?:مزيف|حقيقي|fake|real)"
)

# Follow-up cues that need the session state ("tell me more", "why?", "what do you mean?")
_FOLLOWUP_MORE_EN = re.compile(
    r"^(?:tell me more|more(?: details| info| information)?|explain more|go on|continue|"
    r"what else(?: about it)?|and|and then|anything else|details|what do you mean(?: by that)?|"
    r"what do you mean by (?:it|this|that)|explain what you mean)\s*[?.!]*$", re.IGNORECASE)
_FOLLOWUP_WHY_EN = re.compile(r"^(?:why|why so|why is that|how|how so|how come)\s*[?.!]*$", re.IGNORECASE)
_FOLLOWUP_MORE_AR = re.compile(
    r"^(?:المزيد|المزيد من التفاصيل|مزيد من التفاصيل|تفاصيل اكثر|واصل|اكمل|ماذا ايضا|وبعد|طيب وبعد|"
    r"ماذا تقصد|ماذا تقصد بذلك|قصدك ايه|قصدك اي|ماذا تعني|ماذا تعني بذلك|وضح اكثر|اشرح اكثر)\s*[؟?.!]*$")
_FOLLOWUP_WHY_AR = re.compile(r"^(?:لماذا|ليه|كيف|كيف ذلك|لماذا ذلك|طب ليه)\s*[؟?.!]*$")

# The tiny session frame: which topic should "tell me more" / "why?" expand next?
_FOLLOWUP_TARGETS = {
    "en": {
        "more": {
            "about": "accuracy", "paper": "replication", "replication": "accuracy",
            "improvement": "why_it_works", "why_it_works": "significance", "accuracy": "significance",
            "significance": "limitations", "limitations": "remaining_errors",
            "dataset": "cleaning", "cleaning": "splits", "splits": "labels",
            "primary_model": "limitations", "explanations": "limitations",
            "deep_learning": "limitations", "course_map": "team", "team": "presentation",
            "chatbot": "lesson_chatbot", "lesson_chatbot": "lesson_frame",
            "lesson_frame": "session", "session": "lesson_retrieval",
            "similar_news": "how_to_use", "how_to_use": "similar_news",
            "run_app": "tests", "tests": "about", "presentation": "about", "labels": "dataset",
            "last_result": "explanations", "sbert": "similar_news", "threshold": "accuracy",
            "app_models": "primary_model", "language": "limitations", "calibration": "limitations",
            "lesson_eliza": "lesson_chatbot", "lesson_retrieval": "lesson_chatbot",
            "lesson_encoder": "course_map", "lesson_ir": "similar_news", "chat_help": "chatbot",
        },
        "why": {
            "improvement": "why_it_works", "why_it_works": "significance", "accuracy": "significance",
            "limitations": "remaining_errors", "deep_learning": "improvement",
            "last_result": "explanations", "significance": "limitations",
        },
    },
    "ar": {
        "more": {
            "about": "accuracy", "dataset": "splits", "splits": "dataset", "paper": "improvement",
            "improvement": "why_it_works", "why_it_works": "accuracy", "accuracy": "significance",
            "significance": "limitations", "limitations": "dataset", "similar_news": "about",
            "chatbot": "lesson_chatbot", "lesson_chatbot": "session", "session": "course_map",
            "course_map": "team", "team": "presentation", "presentation": "about",
            "run_app": "about",
        },
        "why": {"improvement": "why_it_works", "why_it_works": "significance",
                "accuracy": "significance", "limitations": "why_it_works"},
    },
}

_KNOWN_TOPICS = {intent for intent, _, _ in FAQ_EN} | {"last_result"}


class FAQRetriever:
    """TF-IDF cosine similarity between a user question and FAQ examples."""

    def __init__(self, faq, threshold=DEFAULT_THRESHOLD):
        self.examples = []
        self.intents = []
        for intent, examples, _ in faq:
            for example in examples:
                self.examples.append(example)
                self.intents.append(intent)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words=_STOP_WORDS, sublinear_tf=True, token_pattern=r"(?u)\b\w\w+\b"
        )
        self.matrix = self.vectorizer.fit_transform([_normalize(e) for e in self.examples])
        self.threshold = threshold
        self._analyzer = self.vectorizer.build_analyzer()
        self._vocab = self.vectorizer.vocabulary_

    def search(self, question):
        """Return (intent, best example question, cosine score).

        If most content words of the question are not in the FAQ vocabulary
        (for example "tell me a joke" or "who won the world cup"), return no match.
        """
        query = _normalize(question)
        if not query:
            return None, None, 0.0
        unigrams = [token for token in self._analyzer(query) if " " not in token]
        if not unigrams:
            return None, None, 0.0
        known = sum(token in self._vocab for token in unigrams)
        if known / len(unigrams) < 0.6:
            return None, None, 0.0
        scores = cosine_similarity(self.matrix, self.vectorizer.transform([query])).ravel()
        best = int(scores.argmax())
        return self.intents[best], self.examples[best], float(scores[best])


def _small_talk_kind(text, lang):
    """Return 'greeting' / 'thanks' / 'bye' when the message is only small talk."""
    plain = re.sub(r"[^\w\s\u0600-\u06FF]", " ", _normalize(text))
    plain = " ".join(plain.split())
    for kind, phrases in SMALL_TALK[lang].items():
        if plain in phrases:
            return kind
    return None


def _clean_context(context):
    """Keep only safe, expected fields from the browser's last analysis result."""
    if not isinstance(context, dict):
        return None
    label = str(context.get("label", "")).lower()
    if label not in {"fake", "real"}:
        return None
    raw_p_fake = context.get("p_fake")
    if isinstance(raw_p_fake, bool) or not isinstance(raw_p_fake, (int, float)):
        return None
    p_fake = float(raw_p_fake)
    if not 0.0 <= p_fake <= 1.0:
        return None
    primary = str(context.get("primary") or "Primary model")[:80]
    agree = context.get("agree") if isinstance(context.get("agree"), bool) else None
    models = []
    raw_models = context.get("models")
    if isinstance(raw_models, dict):
        for name, info in list(raw_models.items())[:8]:
            if not isinstance(info, dict):
                continue
            m_label = str(info.get("label", "")).lower()
            raw_m_p = info.get("p_fake")
            if isinstance(raw_m_p, bool) or not isinstance(raw_m_p, (int, float)):
                continue
            m_p = float(raw_m_p)
            if m_label in {"fake", "real"} and 0.0 <= m_p <= 1.0:
                models.append((str(name)[:60], m_label, m_p))
    return {"label": label, "p_fake": p_fake, "primary": primary, "agree": agree, "models": models}


def _describe_context(ctx, lang):
    """Turn the last analysis result into one short, honest chat answer."""
    verdict_en = "Fake" if ctx["label"] == "fake" else "Real"
    verdict_ar = "مزيف" if ctx["label"] == "fake" else "حقيقي"
    p = ctx["p_fake"]
    model_parts = []
    for name, m_label, m_p in ctx["models"]:
        if lang == "ar":
            m_verdict = "مزيف" if m_label == "fake" else "حقيقي"
            model_parts.append(f"{name}: {m_verdict} (p_fake={m_p:.2f})")
        else:
            m_verdict = "fake" if m_label == "fake" else "real"
            model_parts.append(f"{name} → {m_verdict} (P(fake) = {m_p:.2f})")

    if lang == "ar":
        parts = [f"آخر تحليل: النموذج الأساسي ({ctx['primary']}) توقع «{verdict_ar}» "
                 f"(P(fake) = {p:.2f})."]
        if model_parts:
            parts.append("نتائج الموديلات: " + "؛ ".join(model_parts) + ".")
        if ctx["agree"] is False:
            parts.append("الموديلات غير متفقة، فتعامل مع النتيجة كغير مؤكدة.")
        elif ctx["agree"] is True:
            parts.append("كل الموديلات المحمّلة متفقة على هذا التصنيف.")
        parts.append("تذكّر: هذه إشارة أسلوب من بيانات ISOT وليست فحص حقائق؛ لوحة النتيجة في الصفحة "
                     "تعرض أهم الكلمات وn-grams التي أثّرت في الموديلات الخطية.")
        return " ".join(parts)

    parts = [f"Your last analysis: {ctx['primary']} predicted {verdict_en} (P(fake) = {p:.2f})."]
    if model_parts:
        parts.append("Model scores: " + "; ".join(model_parts) + ".")
    if ctx["agree"] is False:
        parts.append("The models do not all agree, so treat this verdict as uncertain.")
    elif ctx["agree"] is True:
        parts.append("All loaded models agree on this label.")
    parts.append("Remember: this is a style signal learned from ISOT-style news, not a fact-check. "
                 "The result panel lists the top words and character n-grams behind the linear models.")
    return " ".join(parts)


def _clean_state(state):
    """Read the small frame the browser sends back from the previous turn."""
    topic, turns = None, 0
    if isinstance(state, dict):
        if isinstance(state.get("topic"), str) and state["topic"] in _KNOWN_TOPICS:
            topic = state["topic"]
        raw_turns = state.get("turns")
        if isinstance(raw_turns, int) and not isinstance(raw_turns, bool) and 0 <= raw_turns < 1_000_000:
            turns = raw_turns
    return topic, turns


def _followup_kind(text, lang):
    """Return 'more' or 'why' for short follow-up messages, else None."""
    normalized = _normalize(text)
    if lang == "ar":
        if _FOLLOWUP_MORE_AR.match(normalized):
            return "more"
        if _FOLLOWUP_WHY_AR.match(normalized):
            return "why"
        return None
    if _FOLLOWUP_MORE_EN.match(normalized):
        return "more"
    if _FOLLOWUP_WHY_EN.match(normalized):
        return "why"
    return None


def _describe_session(topic, ctx, turns, lang):
    """Transparently show what the tiny session frame currently remembers."""
    if lang == "ar":
        verdict = None if ctx is None else ("مزيف" if ctx["label"] == "fake" else "حقيقي")
        latest = f"متوفر ({verdict})" if ctx is not None else "لا يوجد بعد"
        return (f"في هذه الجلسة أحتفظ بإطار صغير: الموضوع = {topic or 'لا يوجد بعد'}، "
                f"عدد الأدوار = {turns}، وآخر تحليل = {latest}. لا يُحفظ شيء في قاعدة بيانات "
                "على السيرفر؛ زر المسح يعيد ضبط الجلسة.")
    latest = f"attached ({ctx['label']})" if ctx is not None else "none yet"
    return (f"In this browser session I keep a small frame: topic = {topic or 'none yet'}, turns = {turns}, "
            f"and latest analysis = {latest}. Nothing is stored in a server database; the clear button "
            "resets it.")


class ProjectChatbot:
    """Rule + retrieval + session-frame + page-context bot (NLP2 Chatbots lecture)."""

    def __init__(self):
        self.retrievers = {"en": FAQRetriever(FAQ_EN), "ar": FAQRetriever(FAQ_AR)}
        self.answers = {
            "en": {intent: answer for intent, _, answer in FAQ_EN},
            "ar": {intent: answer for intent, _, answer in FAQ_AR},
        }

    @staticmethod
    def _result(reply, source, intent, matched, confidence, lang, suggestions, state):
        return {
            "reply": reply,
            "source": source,
            "intent": intent,
            "matched": matched,
            "confidence": round(confidence, 3),
            "lang": lang,
            "suggestions": list(suggestions),
            "state": state,
        }

    def _suggestions(self, lang, intent):
        return FOLLOW_UPS[lang].get(intent) or DEFAULT_SUGGESTIONS[lang]

    def reply(self, text, context=None, state=None):
        """Answer one chat message. Returns a JSON-serializable dict.

        state is the dict returned by the previous call (or None on the first
        message).  context is an optional summary of the page's latest analysis.
        """
        message = " ".join(str(text or "").split())[:MAX_MESSAGE_CHARS]
        lang = "ar" if _ARABIC_RE.search(message) else "en"
        topic_in, turns_in = _clean_state(state)
        ctx = _clean_context(context)

        if not message:
            return self._result(
                "Type a question about the project — for example, 'How accurate is the model?'",
                "empty", None, None, 0.0, lang, DEFAULT_SUGGESTIONS[lang],
                {"topic": topic_in, "turns": turns_in},
            )

        turns = turns_in + 1

        def finish(answer, source, intent, matched=None, score=0.0, suggestions=None, topic=None):
            next_topic = topic_in if topic is None else topic
            return self._result(answer, source, intent, matched, score, lang,
                                suggestions or DEFAULT_SUGGESTIONS[lang],
                                {"topic": next_topic, "turns": turns})

        # 1) Pure small talk (greeting / how-are-you / thanks / goodbye) - rule layer
        kind = _small_talk_kind(message, lang)
        if kind:
            return finish(SMALL_TALK_REPLIES[lang][kind], "rule", kind, score=1.0)

        # 2) Strip a leading greeting ("hi, how accurate is it?") and continue
        question = message
        lead = _LEADING_GREETING_RE.match(_normalize(message))
        if lead:
            question = lead.group(1).strip()

        # 3) Short questions made only of stop words ("who are you?")
        plain = " ".join(re.sub(r"[^\w\s]", " ", _normalize(question)).split())
        for pattern, intent in _DIRECT_INTENTS:
            if pattern.match(plain) and intent in self.answers[lang]:
                return finish(self.answers[lang][intent], "retrieval", intent, score=1.0,
                              suggestions=self._suggestions(lang, intent), topic=intent)

        # 4) Follow-ups ("tell me more", "why?") are resolved from the session topic
        follow = _followup_kind(question, lang)
        if follow:
            target = _FOLLOWUP_TARGETS[lang].get(follow, {}).get(topic_in) if topic_in else None
            if target and target in self.answers[lang]:
                return finish(self.answers[lang][target], "followup", target, score=1.0,
                              suggestions=self._suggestions(lang, target), topic=target)
            hints = (
                "على أي موضوع تريد المزيد؟ اسأل عن الورقة أو التحسين أو الدقة أو الحدود."
                if lang == "ar" else
                "Sure — what should I go deeper on: the paper, the improvement, the results, "
                "or the limitations?"
            )
            return finish(hints, "followup", None)

        # 5) Questions about the last analysis shown on the page (page context layer)
        normalized_question = _normalize(question)
        if lang == "ar":
            asks_context = bool(_CONTEXT_RE_AR.search(normalized_question))
            explicit_context = bool(_CONTEXT_EXPLICIT_AR.search(normalized_question))
        else:
            asks_context = bool(_CONTEXT_RE_EN.search(normalized_question))
            explicit_context = bool(_CONTEXT_EXPLICIT_EN.search(normalized_question))
        if asks_context and ctx is not None:
            return finish(_describe_context(ctx, lang), "context", "last_result", score=1.0,
                          suggestions=CONTEXT_SUGGESTIONS[lang], topic="last_result")
        if asks_context and explicit_context:
            missing = (
                "ليس لدي تحليل بعد. الصق مقالة (أو اضغط Load random test article)، اضغط Analyze "
                "article، ثم اسألني مرة أخرى وسأشرح النتيجة واتفاق الموديلات."
                if lang == "ar" else
                "I don't have an analysis yet. Paste an article (or click 'Load random test article'), "
                "press 'Analyze article', then ask me again — I'll explain the verdict and whether "
                "the models agreed."
            )
            return finish(missing, "context", "last_result")

        # 6) FAQ retrieval (TF-IDF cosine similarity) - retrieval layer
        retriever = self.retrievers[lang]
        intent, matched, score = retriever.search(question)
        if intent and score >= retriever.threshold:
            if intent == "session":
                return finish(_describe_session(topic_in, ctx, turns, lang), "session", "session",
                              matched=matched, score=score)
            return finish(self.answers[lang][intent], "retrieval", intent, matched, score,
                          self._suggestions(lang, intent), topic=intent)

        # 7) Fallback with helpful suggestions
        fallback = (
            "لم أجد سؤالًا مطابقًا في قائمة أسئلة المشروع. جرّب صياغة أخرى أو أحد هذه الأسئلة:"
            if lang == "ar" else
            "I couldn't match that to the project FAQ. Try rephrasing it, or pick one of these questions:"
        )
        return finish(fallback, "fallback", None, score=score)


CONTEXT_SUGGESTIONS = {
    "en": ["What do the top words mean?", "What are the limitations?", "How accurate is the model?"],
    "ar": ["ما هي حدود المشروع؟", "ما هي الدقة؟", "ما هو التحسين؟"],
}


# Convenience for callers that do not need to keep a bot instance.
_DEFAULT_BOT = None


def reply(text, context=None, state=None):
    """Module-level shortcut used by app.py and quick experiments."""
    global _DEFAULT_BOT
    if _DEFAULT_BOT is None:
        _DEFAULT_BOT = ProjectChatbot()
    return _DEFAULT_BOT.reply(text, context=context, state=state)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    bot = ProjectChatbot()
    if args:
        print(bot.reply(" ".join(args))["reply"])
        return
    print("Project chatbot. Type 'quit' to stop.")
    print("Try: what is this project | tell me more | why? | ما هو التحسين؟\n")
    state = None
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit", ""}:
            print("Bot: Bye!")
            break
        result = bot.reply(text, state=state)
        state = result["state"]
        print(f"Bot: {result['reply']}\n")


if __name__ == "__main__":
    main()
