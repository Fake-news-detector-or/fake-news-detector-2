# -*- coding: utf-8 -*-
"""
ProjectChatbot - Drop-in replacement for the previous Fake News project chatbot.

Compatible interface:
    bot = ProjectChatbot(metrics=metrics)
    result = bot.reply(user_text, context=last_analysis, state=chat_state)

Returns:
    {
        "reply": str,
        "source": str,
        "suggestions": list[str],
        "state": dict
    }

Architecture:
    Hybrid Rule-Based + Retrieval-Based + lightweight task/context handling.
    It does NOT claim to be a generative LLM or a fact-checking system.
"""

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError as exc:
    raise ImportError(
        "ProjectChatbot needs scikit-learn. Install it with: pip install scikit-learn"
    ) from exc


MAX_MESSAGE_CHARS = 2000
DEFAULT_SIMILARITY_THRESHOLD = 0.34

# Each entry: (alternative ways to ask, answer)
FAQ: List[Tuple[List[str], str]] = [
    (
        ["what is this project", "what does this app do", "what is fake news detection",
         "ايه المشروع", "المشروع بيعمل ايه", "ده بيعمل ايه", "ما هو هذا المشروع"],
        "This project estimates whether an English news article resembles the REAL or FAKE "
        "patterns learned from the ISOT dataset. It is a model prediction, not independent "
        "verification of the story. / المشروع بيتوقع إذا كان أسلوب المقال الإنجليزي يشبه "
        "مقالات REAL أو FAKE في داتا ISOT؛ النتيجة مش تحقق مستقل من صحة الخبر."
    ),
    (
        ["how do i use this app", "how to analyze an article", "what should i paste",
         "ازاي استخدم الموقع", "احلل خبر ازاي", "اكتب ايه"],
        "Paste the headline and article text, or load a sample, then click Analyze Article. "
        "راجع المصدر والتاريخ ومصادر مستقلة قبل مشاركة الخبر."
    ),
    (
        ["what dataset do you use", "what is isot", "ما هي البيانات", "ايه الداتا المستخدمة"],
        "The classifier uses the English ISOT Fake.csv and True.csv dataset. Its labels reflect "
        "the dataset's original categories; they are not an independent fact-check of every article."
    ),
    (
        ["what are the limitations", "can i trust the prediction", "is it always right",
         "ما هي حدود المشروع", "هل النتيجة مؤكدة", "ممكن يغلط"],
        "The model can be wrong and may learn source, topic, or writing-style patterns. "
        "A prediction is not proof. Check the original source, publication date, and independent reporting."
    ),
    (
        ["which models are available", "what models do you use", "ايه الموديلات",
         "ما هي النماذج المستخدمة"],
        "The active application uses three classifiers: BiRNN, LSTM, and the primary "
        "Character TF-IDF + Linear SVM. The SVM is the research-based model extended with "
        "character n-grams and six writing-style features."
    ),
    (
        ["does it work on arabic news", "does it support arabic", "هل يكشف الاخبار العربية",
         "هل يدعم العربية"],
        "The chatbot can understand common Arabic questions, but the Fake News classifiers "
        "were trained/evaluated on English ISOT data. Do not treat their predictions on Arabic "
        "news as validated."
    ),
    (
        ["what is nlp", "define natural language processing", "ما هو nlp", "يعني ايه معالجة اللغة"],
        "NLP (Natural Language Processing) is the field that enables computers to process, "
        "analyze, classify, retrieve, and generate human language."
    ),
    (
        ["what is tf idf", "what is tfidf", "ما هو tf idf", "اشرح tfidf"],
        "TF-IDF represents text numerically. Term Frequency measures how often a term occurs "
        "in a document; Inverse Document Frequency reduces the weight of terms common across "
        "many documents."
    ),
    (
        ["what is svm", "what is support vector machine", "ما هو svm"],
        "SVM is a supervised learning algorithm that finds a decision boundary with a large "
        "margin between classes. With a linear kernel it learns a linear separating boundary."
    ),
    (
        ["what is logistic regression", "explain logistic regression", "ما هو الانحدار اللوجستي"],
        "Logistic Regression is a supervised classifier. It applies a sigmoid to a weighted "
        "combination of features to estimate a class probability, then predicts using a threshold."
    ),
    (
        ["what is naive bayes", "explain naive bayes", "ما هو naive bayes"],
        "Naive Bayes is a probabilistic classifier based on Bayes' theorem. It uses a simplifying "
        "conditional-independence assumption between features."
    ),
    (
        ["what is rnn", "what is recurrent neural network", "ما هي rnn"],
        "An RNN processes a sequence one step at a time and carries a hidden state forward, "
        "allowing token order to influence the prediction."
    ),
    (
        ["what is birnn", "what is bidirectional rnn", "ما هو birnn", "اشرح bidirectional rnn"],
        "BiRNN reads the article sequence in both forward and backward directions. "
        "This lets each token representation use context from both sides before classification."
    ),
    (
        ["what is lstm", "what is long short term memory", "ما هو lstm"],
        "LSTM is a recurrent neural network architecture with gates and a cell state designed "
        "to preserve useful information across longer sequences."
    ),
    (
        ["what is an embedding", "what are embeddings", "ما هو embedding", "يعني ايه embeddings"],
        "An embedding is a dense numeric vector representing a word, sentence, or document. "
        "Semantic embeddings are designed so that related meanings have nearby vectors."
    ),
    (
        ["what is precision", "define precision", "ما هو precision", "اشرح precision"],
        "Precision = TP / (TP + FP). It answers: among items predicted positive, what fraction "
        "were actually positive? Precision is not the same as Accuracy."
    ),
    (
        ["what is recall", "define recall", "ما هو recall", "اشرح recall"],
        "Recall = TP / (TP + FN). It answers: among all actual positive items, what fraction "
        "did the model find?"
    ),
    (
        ["what is f1", "what is f1 score", "ما هو f1", "اشرح f1"],
        "F1 is the harmonic mean of Precision and Recall: 2 * (Precision * Recall) / "
        "(Precision + Recall). It balances false positives and false negatives."
    ),
    (
        ["what is accuracy", "define accuracy", "ما هي accuracy", "يعني ايه accuracy"],
        "Accuracy = (TP + TN) / (TP + TN + FP + FN). It is the fraction of all predictions "
        "that were correct. It can be misleading with imbalanced classes."
    ),
    (
        ["what is fake news", "define fake news", "ما هي الاخبار المزيفة", "يعني ايه fake news"],
        "In this project, FAKE and REAL refer to the labels supplied by the ISOT dataset. "
        "They should not be interpreted as a live independent fact-check."
    ),
    (
        ["what is overfitting", "why is accuracy very high", "why 99", "ليه الدقة عالية",
         "يعني ايه overfitting", "هل فيه overfitting"],
        "Overfitting occurs when a model learns training-specific patterns that do not generalize. "
        "A very high score alone does not prove overfitting or prove generalization. Check split "
        "design, duplicate leakage, class balance, and performance on a genuinely held-out set."
    ),
    (
        ["what is attention", "how does attention work", "ما هو attention", "اشرح attention"],
        "Attention assigns weights to relevant parts of an input sequence. A weighted combination "
        "of representations provides context for the current decoding or prediction step."
    ),
    (
        ["what is seq2seq", "what is encoder decoder", "ما هو encoder decoder"],
        "Seq2Seq uses an encoder to represent an input sequence and a decoder to produce an "
        "output sequence. Attention can help the decoder focus on relevant encoder states."
    ),
    (
        ["what is jaccard similarity", "what is jaccard", "ما هو jaccard"],
        "Jaccard similarity = size of the intersection divided by size of the union of two sets. "
        "For text, it can compare unique tokens while ignoring their frequency."
    ),
    (
        ["what is inverted index", "what are postings", "ما هو inverted index"],
        "An inverted index maps each term to the documents containing it. Search engines use "
        "postings lists to retrieve candidate documents efficiently."
    ),
    (
        ["what is stemming", "what is preprocessing", "ما هو stemming", "يعني ايه preprocessing"],
        "Preprocessing prepares raw text for a model. Depending on the pipeline it may include "
        "normalization, URL removal, tokenization, stop-word handling, stemming, or lemmatization."
    ),
    (
        ["how does the chatbot work", "how do you work", "ازاي الشات بيشتغل",
         "انت بتشتغل ازاي", "نوع الشات بوت ايه"],
        "This is a hybrid Rule-Based + Retrieval-Based chatbot. Rules handle greetings, metrics, "
        "and the latest analysis; TF-IDF with character n-grams and cosine similarity retrieves "
        "the closest prepared FAQ answer. It is not a generative LLM."
    ),
    (
        ["what is rule based chatbot", "explain rule based chatbot", "ما هو rule based chatbot"],
        "A Rule-Based chatbot follows explicit patterns, keywords, conditions, and response rules. "
        "It is predictable and easy to audit, but its coverage depends on the rules written by the developer."
    ),
    (
        ["what is retrieval based chatbot", "explain retrieval chatbot", "ما هو retrieval chatbot"],
        "A Retrieval-Based chatbot selects an existing response from a knowledge base. Here, "
        "TF-IDF character n-grams and cosine similarity rank FAQ examples; no new answer is generated."
    ),
    (
        ["what is generative chatbot", "explain generative chatbot", "ما هو generative chatbot"],
        "A Generative chatbot creates new text using a trained language model. This project chatbot "
        "does not currently use a generative language model."
    ),
    (
        ["what is frame based chatbot", "what are slots", "ما هو frame based chatbot"],
        "A Frame-Based chatbot collects values for predefined slots needed to complete a task, "
        "such as destination, date, and number of nights. This project uses only lightweight context "
        "for article analysis, not a full booking-style frame system."
    ),
    (
        ["how do recommendations work", "similar news", "الترشيحات", "الاخبار المشابهة"],
        "The application can compare article text with other stored articles and rank similar items. "
        "The exact recommendation behavior depends on the recommendation module connected to the page."
    ),
    (
        ["what is the paper", "research paper", "ايه الورقة", "ايه البونص"],
        "For research-paper claims and reported improvements, use the project's actual cited paper "
        "and experiment logs. Do not treat hard-coded chatbot text as evidence of a published result."
    ),
]


def normalize(text: Any) -> str:
    """Normalize Arabic and English text for robust matching."""
    value = str(text or "").strip().lower()
    value = value.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    value = value.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    value = value.replace("ة", "ه")
    value = re.sub(r"[\u064B-\u065F\u0670]", "", value)  # Arabic diacritics
    value = value.replace("’", "'")
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"[^\w\s+#.-]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text or "")))


def percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if number > 1:
        number /= 100.0
    number = min(1.0, max(0.0, number))
    return f"{number:.2%}"


def _safe_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
        return result if result == result else None
    except (TypeError, ValueError):
        return None


def _metric_value(row: Any, key: str) -> Optional[float]:
    if not isinstance(row, dict):
        return None
    aliases = {
        "accuracy": ["accuracy", "acc", "test_accuracy"],
        "precision": ["precision", "prec"],
        "recall": ["recall", "sensitivity"],
        "f1": ["f1", "f1_score", "f1-score"],
    }
    for alias in aliases.get(key, [key]):
        if alias in row:
            return _safe_float(row[alias])
    return None


def _metric_answer(metrics: Any, topic: Optional[str], arabic: bool) -> str:
    if not isinstance(metrics, dict) or not metrics:
        return ("مفيش Metrics محفوظة حاليًا. راجع جدول التقييم في الصفحة."
                if arabic else "No saved evaluation metrics are available. Check the evaluation panel.")

    labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
    }
    lines = ["مقاييس الاختبار المحفوظة:" if arabic else "Saved evaluation metrics:"]

    found = False
    for model_name, row in metrics.items():
        if topic and topic not in str(model_name).lower():
            continue
        values = []
        for key, label in labels.items():
            value = _metric_value(row, key)
            if value is not None:
                values.append(f"{label}: {percent(value)}")
        # Support a flat metrics dict such as {"accuracy": 0.97, ...}
        if not values and any(k in metrics for k in ("accuracy", "precision", "recall", "f1")):
            values = [
                f"{label}: {percent(v)}"
                for key, label in labels.items()
                if (v := _metric_value(metrics, key)) is not None
            ]
            model_name = "Model"
        if values:
            found = True
            lines.append(f"{model_name} — " + " | ".join(values))

    if not found:
        return ("مش لاقي مقاييس محفوظة للموديل ده." if arabic
                else "No saved metrics were found for that model.")
    lines.append(
        "ملحوظة: Accuracy غير Precision وRecall وF1."
        if arabic else "Note: Accuracy, Precision, Recall, and F1 measure different things."
    )
    return "\n".join(lines)


def explain(data: Any, arabic: bool = False) -> str:
    """Explain the latest prediction safely; never describe it as verified truth."""
    if not isinstance(data, dict) or str(data.get("label", "")).lower() not in ("real", "fake"):
        return ("حلل خبر الأول، وبعدها أقدر أشرح النتيجة."
                if arabic else "Analyze an article first so I can explain its result.")

    label = str(data.get("label", "")).lower()
    p_fake = _safe_float(data.get("p_fake"))
    if p_fake is None:
        return ("بيانات احتمال التصنيف مش موجودة أو غير صالحة. أعد تحليل الخبر."
                if arabic else "The prediction probability is missing or invalid. Please analyze again.")

    # Some integrations send probabilities as 0..100; normalize to 0..1.
    if p_fake > 1:
        p_fake /= 100.0
    p_fake = min(1.0, max(0.0, p_fake))
    confidence = p_fake if label == "fake" else 1.0 - p_fake

    preview = str(data.get("preview") or data.get("headline") or "")[:180]
    model = str(data.get("primary") or data.get("model") or "الموديل")
    count = data.get("count", "غير محدد")
    used = data.get("used", "غير محدد")
    verdict = "مزيف" if label == "fake" else "حقيقي"

    if arabic:
        answer = (
            f"الموديل: {model}\n"
            f"التوقع: {verdict}\n"
            f"درجة ثقة الموديل في الفئة المتوقعة: {percent(confidence)}\n"
            f"عدد الكلمات قبل التجهيز: {count}\n"
            f"عدد الكلمات بعد التجهيز: {used}"
        )
        if preview:
            answer += f"\nمقتطف الخبر: «{preview}»"
        answer += "\nدي نتيجة تصنيف آلي مبنية على أنماط الداتا، وليست إثباتًا مستقلًا لصحة الخبر."
    else:
        answer = (
            f"Model: {model}\n"
            f"Prediction: {label.upper()}\n"
            f"Model confidence in predicted class: {percent(confidence)}\n"
            f"Words before preprocessing: {count}\n"
            f"Words after preprocessing: {used}"
        )
        if preview:
            answer += f"\nArticle preview: “{preview}”"
        answer += "\nThis is a model prediction based on learned dataset patterns, not independent fact verification."

    reference = str(data.get("reference", "")).lower()
    if reference in ("real", "fake"):
        answer += (f"\nتصنيف الداتا: {reference}" if arabic else f"\nDataset label: {reference}")

    models = data.get("models")
    if isinstance(models, dict) and models:
        answer += "\n\nمقارنة الموديلات:" if arabic else "\n\nModel comparison:"
        for name, row in models.items():
            if isinstance(row, dict) and _safe_float(row.get("p_fake")) is not None:
                answer += f"\n{name}: P(fake) = {percent(row['p_fake'])}"

    if data.get("case_changed"):
        answer += ("\nتنبيه: تغيير حالة الحروف أثّر في النتيجة؛ راجع ثبات المعالجة."
                   if arabic else "\nWarning: changing letter case affected the prediction; check preprocessing consistency.")
    if data.get("translation"):
        answer += "\n" + str(data["translation"])[:500]
    return answer


class ProjectChatbot:
    """
    Drop-in hybrid chatbot.

    Keep the old calling pattern:
        chatbot = ProjectChatbot(metrics)
        result = chatbot.reply(text, context, state)

    Optional state is returned on every turn and should be passed into the next turn.
    """

    def __init__(
        self,
        metrics: Optional[Dict[str, Any]] = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ):
        self.metrics = metrics or {}
        self.similarity_threshold = float(similarity_threshold)
        self.questions: List[str] = []
        self.answers: List[str] = []

        for examples, answer in FAQ:
            for example in examples:
                cleaned = normalize(example)
                if cleaned:
                    self.questions.append(cleaned)
                    self.answers.append(answer)

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            lowercase=False,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(self.questions)

    def _suggestions(self, arabic: bool) -> List[str]:
        if arabic:
            return [
                "اشرح نتيجة آخر تحليل",
                "ما الفرق بين Precision وRecall؟",
                "ازاي الشات بوت بيشتغل؟",
                "ايه الموديلات المستخدمة؟",
            ]
        return [
            "Explain my last analysis",
            "What is the difference between Precision and Recall?",
            "How does this chatbot work?",
            "Which models are used?",
        ]

    def _detect_topic(self, question: str, state: Dict[str, Any]) -> Optional[str]:
        aliases = {
            "lstm": ["lstm", "long short term memory"],
            "logistic": ["logistic", "logistic regression"],
            "sbert": ["sbert", "sentence bert"],
            "char": ["char", "character tfidf", "character tf-idf"],
            "birnn": ["birnn", "bi-rnn", "bidirectional rnn"],
            "svm": ["svm", "support vector machine"],
        }
        for topic, words in aliases.items():
            if any(word in question for word in words):
                return topic
        previous = state.get("topic")
        return previous if previous in aliases else None

    def _rule_response(
        self,
        original: str,
        question: str,
        context: Any,
        state: Dict[str, Any],
        arabic: bool,
    ) -> Optional[Tuple[str, str, Optional[str]]]:
        """Return (answer, source, topic) for high-confidence rules."""
        topic = self._detect_topic(question, state)

        if len(original) > MAX_MESSAGE_CHARS:
            return (
                ("الرسالة طويلة جدًا. اختصر السؤال في حدود 2000 حرف."
                 if arabic else "Your message is too long. Please keep it under 2,000 characters."),
                "Rule-Based", topic
            )

        if re.search(r"^(hi|hello|hey|مرحبا|اهلا|السلام عليكم|صباح الخير|مساء الخير)$", question):
            return (
                ("أهلًا! اسألني عن المشروع أو الموديلات أو مقاييس التقييم أو آخر تحليل."
                 if arabic else "Hello! Ask me about the project, models, evaluation metrics, or your latest analysis."),
                "Rule-Based", topic
            )

        if re.search(r"(explain|اشرح|فسر).*(last|latest|result|analysis|النتيج|التحليل)|"
                     r"(نتيجة|تحليل).*(الاخير|الأخير|السابق)", question):
            return explain(context, arabic), "Analysis", topic

        if re.search(r"(precision|recall|f1|accuracy|الدقه|الدقة|الاستدعاء)", question):
            # If the user asks for a definition, retrieve its exact FAQ definition.
            if re.search(r"(what is|define|يعني ايه|ما هو|اشرح)", question):
                return None
            metric_text = _metric_answer(self.metrics, topic, arabic)
            return metric_text, "Metrics", topic

        if re.search(r"(why|ليه|لماذا|سبب).*(fake|real|مزيف|حقيقي)|"
                     r"(ليه|لماذا).*(الخبر|التوقع)", question):
            if isinstance(context, dict):
                return explain(context, arabic), "Analysis", topic
            return (
                ("لسه مفيش تحليل سابق أقدر أفسره. حلل خبر الأول."
                 if arabic else "There is no previous analysis to explain. Analyze an article first."),
                "Analysis", topic
            )

        if re.search(r"(what did you predict|prediction|نتيجة الخبر|توقع الخبر)", question):
            return explain(context, arabic), "Analysis", topic

        if re.search(r"(what is my model|model accuracy|دقة الموديل|دقة موديل)", question):
            return _metric_answer(self.metrics, topic, arabic), "Metrics", topic

        return None

    def _retrieve(self, question: str, arabic: bool) -> Tuple[str, float]:
        vector = self.vectorizer.transform([question])
        scores = cosine_similarity(vector, self.matrix)[0]
        best_index = int(scores.argmax())
        score = float(scores[best_index])
        if score < self.similarity_threshold:
            return (
                "مش متأكد إني فهمت السؤال. جرّب تسأل عن المشروع أو موديل معين أو نتيجة التحليل أو مقاييس التقييم."
                if arabic else
                "I'm not confident I understood. Ask about the project, a model, the latest analysis, or evaluation metrics."
            ), score
        return self.answers[best_index], score

    def reply(self, text: Any, context: Any = None, state: Any = None) -> Dict[str, Any]:
        original = str(text or "").strip()
        arabic = is_arabic(original)
        current_state = dict(state) if isinstance(state, dict) else {}
        suggestions = self._suggestions(arabic)

        if not original:
            return {
                "reply": "اكتب سؤالك الأول." if arabic else "Please enter a question.",
                "source": "Rule-Based",
                "suggestions": suggestions,
                "state": current_state,
            }

        question = normalize(original)
        topic = self._detect_topic(question, current_state)

        ruled = self._rule_response(
            original=original,
            question=question,
            context=context,
            state=current_state,
            arabic=arabic,
        )

        if ruled is not None:
            answer, source, detected_topic = ruled
        else:
            answer, similarity = self._retrieve(question, arabic)
            source = "Retrieval-Based"
            detected_topic = topic
            current_state["last_similarity"] = round(similarity, 4)

        if detected_topic:
            current_state["topic"] = detected_topic
        current_state["last_source"] = source
        current_state["last_question"] = original[:MAX_MESSAGE_CHARS]

        return {
            "reply": answer,
            "source": source,
            "suggestions": suggestions,
            "state": current_state,
        }


# Optional quick self-test. Safe to remove; it runs only when this file is executed directly.
if __name__ == "__main__":
    bot = ProjectChatbot(metrics={
        "SVM": {"accuracy": 0.97, "precision": 0.96, "recall": 0.95, "f1": 0.955}
    })

    tests = [
        "What is SVM?",
        "ما هو precision؟",
        "اشرح نتيجة آخر تحليل",
        "How does the chatbot work?",
        "What is the difference between recall and precision?",
    ]

    state = {}
    for question in tests:
        result = bot.reply(question, context=None, state=state)
        state = result["state"]
        print("\nUSER:", question)
        print("BOT:", result["reply"])
        print("SOURCE:", result["source"])
