import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_MESSAGE_CHARS = 500
FAQ = [
    (["why 99", "why 100", "overfitting", "why is it always 99", "is it overfitting"],
     "The live SVM uses a subject-held-out stress test and keeps repeated titles in one split. Its score gap is shown in the evaluation panel. ISOT has source and topic bias, and its subject categories are not publisher identities, so this does not prove real-world accuracy."),
    (["ليه 99", "ليه دايما 99", "فيه اوفر فيتينج", "هل فيه overfitting"],
     "أعدنا تدريب SVM بعد حذف المقالات المتطابقة وحجز فئات موضوع كاملة للاختبار، مع منع تداخل العناوين. ده اختبار أصعب، لكنه لا يثبت التعميم على مصادر جديدة؛ تصنيفات ISOT مش تدقيقًا مستقلًا للحقيقة."),
    (["what is attention", "translation attention", "how does attention work"],
     "For every Arabic word, the decoder scores the English encoder states. Softmax turns these scores into weights. The weighted sum is the context for that word."),
    (["what is jaccard", "jaccard similarity"],
     "Jaccard divides the number of shared terms by the number of distinct terms in either text. It ignores repeated words."),
    (["what is an inverted index", "what are postings"],
     "An inverted index links each term to a list of document IDs. AND intersects lists, OR combines them and NOT removes matching documents."),
    (["ما هو الانتباه", "اشرح attention", "يعني ايه attention"],
     "مع كل كلمة عربي، الـDecoder بيحسب أوزان لكلمات الجملة الإنجليزية. مجموع أوزان كل صف واحد. الجدول بيشرح الترجمة بس."),
    (["encoder decoder", "what is seq2seq", "how do you translate", "what is decoding"],
     "A GRU encoder reads the English result. A GRU decoder generates Arabic words until the end token. This demo learned four phrases."),
    (["ايه هو الانكودر", "ازاي بتترجم", "اشرح الديكودر"],
     "الـEncoder بيقرأ عبارة النتيجة والـDecoder بيولدها بالعربي كلمة كلمة. المثال اتدرب على أربع عبارات بس."),
    (['what is this project about', 'what is this project', 'what does this app do', 'what is this', 'whats this', 'what is it', 'what do you do', 'what can you do', 'what can u do', 'whats dis', 'what is this project', 'help', 'what is this app'],
     'This app estimates whether an English news article looks real or fake. Paste the article or load a sample, then click Analyze article. The prediction is based on writing patterns, not verified facts.'),
    (['how do i use this app', 'how to use this app', 'how do i use the website', 'what do i paste', 'how do i use it', 'how to use'],
     "Paste a headline and article text (or click 'Load random test article'), then press 'Analyze article'."),
    (['what dataset do you use', 'what dataset is this', 'what data do you use'],
     'The live SVM uses the original English ISOT Fake.csv and True.csv files. Exact duplicate articles are removed and repeated headlines stay in one split. Labels describe the dataset categories, not an independent fact-check.'),
    (['what are the limitations', 'what are the weaknesses', 'what are the drawbacks', 'can i trust this', 'is it always right', 'is this reliable'],
     'It can be wrong. It learned patterns in English ISOT articles. Check the original source, date and independent reporting before sharing.'),
    (['how are articles labeled', 'what do fake and real labels mean', 'who labelled the data'],
     "ISOT labels come from the original dataset: Fake.csv articles are label 1 and True.csv articles are label 0. They reflect the dataset's source labels, not an independent fact-check of every story."),
    (['which models are available', 'what are the models', 'what models do you use', 'models'],
     'Available models — TF-IDF + Logistic Regression, BiRNN, LSTM, SBERT + SVM, Char TF-IDF + SVM.'),
    (['does it work on arabic', 'does it work on arabic news', 'does it support arabic'],
     'The fake-news models are trained and evaluated on English ISOT articles only, so they are not validated for Arabic or other languages.'),
    (['what is nlp', 'what is natural language processing', 'define nlp'],
     'NLP (Natural Language Processing) is the field that helps computers work with human text and speech — for example classifying an article, retrieving documents, translating, or chatting.'),
    (['what is tf idf', 'what is tfidf', 'what is tf-idf'],
     'TF-IDF scores each word (or n-gram) by how often it appears in a document (TF) multiplied by how rare it is across all documents (IDF), so very common words score low and topic words score high.'),
    (['what is svm', 'what is a linear svm', 'what is support vector machine'],
     'A Support Vector Machine (SVM) is a supervised classifier that finds the boundary with the widest margin between classes.'),
    (['what is logistic regression', 'explain logistic regression', 'define logistic regression'],
     'Logistic regression is a linear classifier: it takes a weighted sum of the features, turns it into a probability with the sigmoid function, and picks a class using a threshold.'),
    (['what is naive bayes', 'what is multinomial naive bayes', 'explain naive bayes'],
     "Multinomial Naive Bayes is a probabilistic classifier that counts how often each word appears in each class and applies Bayes' theorem, assuming words are independent given the class (a 'naive' assumption)."),
    (['what is lstm', 'what is an lstm', 'what is long short term memory'],
     'An LSTM (Long Short-Term Memory) is a recurrent neural network built to keep information over long sequences.'),
    (['what is rnn', 'what is a recurrent neural network', 'explain rnn'],
     'A recurrent neural network (RNN) processes a sequence step by step and carries a hidden state from one token to the next, so word order matters.'),
    (['what is an embedding', 'what are embeddings', 'what is word embedding'],
     'An embedding is a dense vector of numbers that represents a word or a whole sentence so texts with similar meaning sit close together.'),
    (['what is precision', 'what is recall', 'what is f1'],
     'Accuracy = correct predictions ÷ all predictions.'),
    (['what is fake news', 'what is fake news detection', 'define fake news'],
     'Fake news here means news-like articles labelled fake in the ISOT dataset (Fake.csv), as opposed to real articles (True.csv).'),
    (['ما هو هذا المشروع', 'عن ماذا المشروع', 'ما هذا التطبيق', 'ايه ده', 'ده بيعمل ايه', 'ايه المشروع', 'انت مين'],
     'ده مشروع بيحلل أسلوب كتابة الأخبار الإنجليزية وبيتوقع إذا كان الخبر حقيقي أو مزيف. جرّب مثال جاهز أو الصق خبر واضغط Analyze article. النتيجة توقع ومحتاجة مراجعة المصدر.'),
    (['ما هي حدود المشروع', 'ما هي العيوب', 'هل يكشف الحقائق', 'ممكن يغلط', 'اثق فيه'],
     'ممكن يغلط لأنه اتعلم من أخبار إنجليزية في ISOT. راجع المصدر والتاريخ وقارن الخبر بمصادر مستقلة.'),
    (['ما هي البيانات', 'ما هو الداتاست', 'isot'],
     'الموديل الحالي بيتدرب على ملفات ISOT الأصلية Fake.csv وTrue.csv. بنحذف المقالات المتطابقة ونحط العناوين المتكررة في نفس التقسيم. التسميات تصنيف الداتاست وليست فحص حقائق مستقلًا.'),
    (['كيف استخدم التطبيق', 'ازاي استخدم الموقع', 'كيف احلل مقال', 'ازاي استخدمه', 'اكتب ايه'],
     'الصق عنوانًا ونص مقال إنجليزي (أو اضغط «Load random test article») ثم اضغط «Analyze article».'),
    (['كيف تم وسم المقالات', 'ما معني fake و real', 'من وضع التسميات'],
     'تسميات ISOT تأتي من الداتاست الأصلي: مقالات Fake.csv تسميتها 1 والمقالات الحقيقية True.csv تسميتها 0، ونحوّلها إلى 1 = fake و0 = real. تعكس مصدر الداتاست ولا تمثل فحص حقائق مستقلًا لكل مقالة.'),
    (['ايه الموديلات المتاحة', 'الموديلات ايه'],
     'الموديلات المتاحة — TF-IDF + Logistic Regression, BiRNN, LSTM, SBERT + SVM, Char TF-IDF + SVM.'),
    (['هل يعمل على العربيه', 'هل يدعم العربيه', 'ما هي اللغات المدعومه'],
     'موديلات كشف الأخبار مدربة ومقيّمة على مقالات ISOT الإنجليزية فقط، لذا ليست مجربة على العربية أو غيرها. مساعد المحادثة نفسه يفهم أسئلة عربية شائعة، لكن المصنف إنجليزي فقط.'),
    (['ما هو nlp', 'ما هو معالجه اللغه الطبيعيه', 'ما هي معالجه اللغات الطبيعيه'],
     'NLP (معالجة اللغات الطبيعية) مجال يجعل الحاسب يتعامل مع النصوص والكلام البشري: تصنيف المقالات، الاسترجاع، الترجمة، والمحادثة.'),
    (['ما هو tf-idf', 'ما هو tfidf', 'ما هو tf idf'],
     'TF-IDF يعطي كل كلمة (أو n-gram) وزنًا = تكرارها في المقالة (TF) مضروبًا في ندرتها بين كل المقالات (IDF)، فالكلمات الشائعة وزنها منخفض والكلمات المميزة وزنها مرتفع.'),
    (['ما هو svm', 'ما هو الـ svm', 'ما هو support vector machine'],
     'Support Vector Machine (SVM) مصنف خاضع للإشراف يبحث عن الحد الفاصل بأكبر هامش بين الفئتين.'),
    (['ما هو logistic regression', 'ما هو الانحدار اللوجستي', 'اشرح logistic regression'],
     'Logistic Regression مصنف خطي يحول مجموعًا موزونًا للخصائص إلى احتمال عبر دالة sigmoid ثم يقرر الفئة بعتبة.'),
    (['ما هو naive bayes', 'ما هو naive bayes classifier', 'ما هو multinomial naive bayes'],
     'Multinomial Naive Bayes مصنف احتمالي يعد تكرار كل كلمة في كل فئة ويطبق مبرهنة Bayes بافتراض «ساذج» أن الكلمات مستقلة عن بعضها داخل الفئة.'),
    (['ما هو lstm', 'ما هو الـ lstm', 'ما هو long short term memory'],
     'LSTM (Long Short-Term Memory) شبكة عصبية متكررة مصممة للاحتفاظ بالمعلومة عبر تسلسلات طويلة.'),
    (['ما هو rnn', 'ما هي الشبكه العصبيه المتكرره', 'ما هو recurrent neural network'],
     'الشبكة العصبية المتكررة (RNN) تعالج التسلسل خطوة بخطوة وتنقل حالة مخفية (hidden state) من كلمة إلى التالية، لذلك يهم الترتيب.'),
    (['ما هو الـ embedding', 'ما هي embeddings', 'ما هو word embedding'],
     'الـ embedding متجه كثيف من الأرقام يمثل كلمة أو جملة كاملة بحيث تقترب المعاني المتشابهة.'),
    (['ما معني الدقه', 'ما هو الـ precision', 'ما هو الـ recall'],
     'الدقة Accuracy = عدد التوقعات الصحيحة ÷ كل التوقعات.'),
    (['ما هو fake news', 'ما هي الاخبار المزيفه', 'ما معني fake news'],
     '«الأخبار المزيفة» هنا تعني المقالات الشبيهة بالأخبار الموسومة fake في داتاست ISOT (Fake.csv) مقابل المقالات الحقيقية (True.csv).'),
    (['what is stemming', 'stemming'],
     'Stemming reduces related words to a shared stem. Our search matches voting and votes this way.'),
    (["what is preprocessing", "how do you clean text", "preprocessing steps"],
     "We remove links and source tags. For the recurrent models we also lowercase, remove stop words and lemmatize. Search uses stemming to match related terms."),
    (["what is collaborative filtering", "item item cf", "what is cf"],
     "Each tab is one row and each saved article is a column. When tabs save some of the same articles, cosine similarity helps suggest new articles."),
    (["يعني ايه تنظيف النص", "ازاي بتنضف الخبر"],
     "بنشيل الروابط وعلامات المصدر. للموديلات المتكررة بنوحّد حالة الحروف ونشيل الكلمات الشائعة ونرجّع الكلمات لصيغتها الأساسية."),
    (['what is ir', 'ranked list', 'what is ranking', 'what is a ranked list', 'how does search work'],
     'Search finds matching article openings with an inverted index, then ranks them by TF-IDF cosine similarity. Try election AND vote.'),
    (['how do recommendations work', 'similar news', 'recommendation list'],
     'We compare the opening of your article with other articles. Save results to personalize the next list.'),
    (["what is the paper", "research paper", "what is the improvement", "bonus", "double bonus", "paper architecture"],
     "Malarvizhi (JETIR, October 2026) joins word and character TF-IDF before a linear SVM. We added six writing-style features. On our 2,000 test articles accuracy rose from 98.70% to 99.45%. The published 99.81% used a different test set."),
    (["ايه البونص", "الدبل بونص", "ايه الورقة", "عدلتوا ايه", "ايه التحسين"],
     "ورقة أكتوبر 2026 دمجت الكلمات ومقاطع الحروف قبل SVM. أضفنا فرع لأسلوب الكتابة. على نفس ألفين خبر عندنا الدقة زادت من 98.70% إلى 99.45%. اختبار الورقة مختلف."),
    (['how accurate is the model', 'accuracy', 'test accuracy'],
     'Check the subject-held-out stress test in the evaluation panel. A single prediction score is not a measurement of model accuracy, and the dataset labels are not independent fact checks.'),
    (['ازاي البحث بيشتغل', 'البحث'],
     'بندور على الكلمات بعد اختصارها لجذر تقريبي، وبنرتب الأخبار حسب تشابهها مع سؤالك.'),
    (['الترشيحات', 'الاخبار المشابهة'],
     'بنقارن بداية الخبر بأخبار تانية، ولو حفظت أخبار بناخدها في الاعتبار.'),
    (['الدقة كام', 'دقة الموديل'],
     'الدقة في جدول الاختبار تحت. نسبة الخبر الواحد بتوضح توقع الموديل للخبر ده بس.'),
    (['ازاي الشات بيشتغل', 'انت بتشتغل ازاي'],
     'بفهم الأسئلة المتكررة بالتشابه، وبقرأ آخر نتيجة من الصفحة.'),
    (['how does the chatbot work', 'who are you'],
     'I use rules for your last result and TF-IDF similarity for common questions.'),
]

def normalize(text):
    text = text.lower().replace("’", "").replace("'", "")
    return " ".join(re.findall(r"\w+", text))

def percent(score):
    if score > 0.99995:
        return ">99.99%"
    if score < 0.00005:
        return "<0.01%"
    return f"{score:.2%}"

def explain(data, arabic):
    if not isinstance(data, dict) or data.get("label") not in ("real", "fake"):
        return "حلل خبر الأول." if arabic else "Analyze an article first so I can explain the result."
    preview = str(data.get("preview", ""))[:160]
    label = data["label"]
    model = data.get("primary")
    probability = data.get("p_fake")
    if not isinstance(probability, (float, int)):
        return "Please analyze the article again."
    score = probability if label == "fake" else 1 - probability
    count = data.get("count")
    used = data.get("used")
    if arabic:
        verdict = "مزيف" if label == "fake" else "حقيقي"
        answer = f"بداية الخبر «{preview}». دخلت {count} كلمة، وبعد التنظيف استقبل الموديل {used} كلمة. توقع {model} إن الخبر {verdict} بنسبة {percent(score)}. ده توقع من أسلوب الكتابة."
    else:
        answer = f'Input “{preview}” ({count} words). The model received {used} cleaned tokens. {model} predicted {label} ({percent(score)}). This is a style prediction.'
    if data.get("reference") in ("real", "fake"):
        answer += ("\nتصنيف الداتا " if arabic else "\nDataset label · ") + data["reference"]
    if data.get("case_changed"):
        answer += "\n" + ("النتيجة اتغيرت مع الحروف الصغيرة. راجع المصدر." if arabic else "Lowercase text flipped the decision. Check the source.")
    if data.get("translation"):
        answer += "\n" + str(data["translation"])
    models = data.get("models", {})
    if isinstance(models, dict):
        for name, row in models.items():
            if isinstance(row, dict) and isinstance(row.get("p_fake"), (float, int)):
                answer += f"\n{name} • P(fake) {percent(row['p_fake'])}"
    return answer

class ProjectChatbot:
    def __init__(self, metrics=None):
        self.metrics = metrics or {}
        self.questions = []
        self.answers = []
        for examples, answer in FAQ:
            for example in examples:
                self.questions.append(normalize(example))
                self.answers.append(answer)
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.matrix = self.vectorizer.fit_transform(self.questions)

    def reply(self, text, context=None, state=None):
        question = normalize(text)
        arabic = bool(re.search("[ء-ي]", text))
        suggestions = ["What is this project?", "Explain my last analysis", "How do recommendations work?"]
        if arabic:
            suggestions = ["ايه المشروع", "اشرح النتيجة", "الترشيحات"]
        source = "FAQ"
        topic = None
        for name in ["lstm", "logistic", "sbert", "char", "birnn"]:
            if name in question:
                topic = name
                break
        if "99" in question or "overfitting" in question:
            question = "فيه اوفر فيتينج" if arabic else "overfitting"
        elif re.search(r"paper|bonus|الورقة|البونص", question):
            question = "ايه البونص" if arabic else "bonus"
        if re.search(r"accuracy|accurate|دقه|دقة|دقته|دقتها", question):
            if topic is None and isinstance(state, dict) and question not in ["accuracy", "الدقة"]:
                previous = state.get("topic")
                if previous in ["lstm", "logistic", "sbert", "char", "birnn"]:
                    topic = previous
            lines = ["Test accuracy · ISOT"]
            for name, values in self.metrics.items():
                if topic is None or topic in name.lower():
                    lines.append(f"{name} {values['accuracy']:.2%}")
            if len(lines) == 1:
                lines.append("لا توجد دقة اختبار محفوظة لهذا الموديل." if arabic else "No saved test accuracy for this model.")
            answer = "\n".join(lines)
        elif question in ["hi", "hello", "hey", "اهلا", "السلام عليكم"]:
            answer = "أهلاً، اسألني عن المشروع أو النتيجة." if arabic else "Hi! Ask about the project or your last result."
        elif re.search(r"\b(result|results|analysis|input|output|entered|paste[d]|prediction|percentage|my article|my news|what did you read|what did you predict|what did i enter|how many words|what are the percentages|type[d]|explain it|what did i|why|score|scores)\b|نتيج|كام كلمة|كام كلمه|دخلت|كتبت|النسب|حللت|توقع|ليه|التحليل|الخبر ده", question):
            answer = explain(context, arabic)
            source = "Analysis"
        else:
            query = self.vectorizer.transform([question])
            scores = cosine_similarity(query, self.matrix)[0]
            best = scores.argmax()
            answer = self.answers[best]
            if scores[best] < 0.48:
                answer = "ممكن تسألني عن المشروع أو آخر نتيجة؟" if arabic else "I can explain the project, a model or your last result. Which one do you mean?"
        return {"reply": answer, "source": source, "suggestions": suggestions, "state": {"topic": topic}}
