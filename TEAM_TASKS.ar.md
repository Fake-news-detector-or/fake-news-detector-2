# توزيع مهام المشروع — كاشف الأخبار المزيفة (7 أشخاص)

هذه النسخة النهائية الكاملة من المشروع: تنظيف البيانات ← التمثيلات (Embeddings) ← RNN ← LSTM ← التقييم ←
إعادة تنفيذ الورقة البحثية والتحسين ← تطبيق Flask. التوزيع يطابق تصويت الفصل بالضبط:

| الدور في التصويت | عدد الأصوات | الشخص |
|---|---:|---|
| Preprocessing | 1 | الشخص 1 |
| Embedding | 1 | الشخص 2 |
| RNN MODEL | 2 | الشخصان 3 و4 |
| LSTM MODEL | 2 | الشخصان 5 و6 |
| Deployment | 1 | الشخص 7 |
| **المجموع** | **7** | **7 أشخاص** |

> جزء الورقة البحثية والتحسين تابع لمجموعة **LSTM MODEL / التقييم** (الشخص 6)، لأنه يستخدم نفس مسار
> TF-IDF ← مصنّف خطي الموجود في درس Text Classification، ويُقارن بنتائج LSTM.

---

## نظرة سريعة على المشروع

- **البيانات:** ISOT (Fake.csv + True.csv) بعد التنظيف = **38,586 مقالًا**.
- **التسمية:** `1 = Fake` و`0 = Real` (الفئة الإيجابية هي Fake).
- **التقسيم الأساسي:** زمني ومجمّع حسب العنوان **70 / 15 / 15** (Train 27,051 · Val 5,802 · Test 5,733).
- **تقسيم الورقة:** طبقي **60 / 20 / 20** (Test 7,718).
- **الموديلات:** TF-IDF + Logistic Regression · LSTM · SBERT + SVM · **Char TF-IDF (cased) + SVM (تحسين الورقة)**.
- **التطبيق:** Flask API + واجهة `index.html` واحدة (الحكم، نسب كل موديل، التفسير، أخبار مشابهة، مقاييس).
- **الاختبارات:** `python -m pytest tests -q`.

### الملفات المهمة

| المسار | المحتوى |
|---|---|
| `app.py` | خط التشغيل الكامل + Flask API + تحميل الموديلات والتنبؤ |
| `index.html` | الواجهة كاملة (HTML + CSS + JS في ملف واحد) مع لوحة المحادثة الظاهرة في المجال الرئيسي + زر دائري مختصر أسفل اليمين |
| `src/preprocessing.py` | تنظيف خفيف (إزالة تسريب المصدر) + معالجة ثقيلة |
| `src/data.py` | تحميل البيانات، الفلاتر، التقسيم الزمني المجمّع حسب العنوان |
| `src/encoding.py` | ترميز TF-IDF (كلمات + حروف) وترميز LSTM |
| `src/train.py` | LSTM + Baseline (TF-IDF/LogReg) + المقاييس والرسومات |
| `src/sbert_svm.py` | Sentence-BERT + SVM معايرة |
| `src/improved_svm.py` | **التحسين:** Char n-gram TF-IDF (cased) + Linear SVM معايرة |
| `src/recommender.py` | استرجاع الأخبار المشابهة (TF-IDF + SBERT) |
| `src/chatbot.py` | شات بوت المشروع المحلي: قواعد + استرجاع FAQ (عربي/إنجليزي) + إطار جلسة + سياق آخر تحليل |
| `src/birnn.py` | تحميل BiRNN القديم (لا يستخدمه التطبيق) |
| `notebooks/01–04` | Preprocessing · Embeddings · RNN · LSTM |
| `research_paper/` | الورقة PDF، الملخص والهيكل، سكربت إعادة التنفيذ، النتائج، Notebook 05 |
| `docs/` | مخططات المعمارية (`architecture.png`، `paper_improvement.png`) وسكربت توليدها |
| `REPORT.md` / `REPORT.ar.md` | التقرير النهائي الكامل (إنجليزي / عربي) |
| `NLP2_COURSE_MAP.md` | إجابة البيانات الحقيقية، خريطة دروس NLP2، قائمة البونص |
| `lesson_demos/` | 3 عروض مستقلة صغيرة: IR + توصية، شات بوت، encoder–decoder |
| `tests/` | اختبارات الوحدات والـ API (83: `test_core.py` + `test_chatbot.py`) |

---

## الشخص 1 — Preprocessing (التصويت: 1)

**الملفات:** `src/preprocessing.py`، `src/data.py`، `notebooks/01_text_preprocessing.ipynb`، `data/processed/`.

**المهام**
1. تحميل `Fake.csv` و`True.csv` وفحص تسريب المصدر (`subject`، التواريخ، `(Reuters)`، القوالب).
2. تنفيذ `clean_light` (إزالة HTML والروابط والمعرّفات وتاريخ Reuters والقوالب مع الحفاظ على الحالة وعلامات الترقيم)
   و`preprocess_heavy` (lowercase، إزالة stopwords، lemmatisation) للموديلات الكلاسيكية.
3. تطبيق فلاتر الجودة: 20 كلمة على الأقل، إزالة التكرارات والتعارضات، حذف التواريخ غير الصالحة.
4. بناء تقسيم **زمني** 70/15/15 مع تجميع العناوين المتشابهة وكتابة `split_manifest.json`.
5. شرح لماذا التقسيم العشوائي يسرّب المستقبل، ولماذا تجميع العناوين يمنع تسريب النسخ المتشابهة.

**المخرجات:** `data/processed/{train,val,test}.csv`، `split_manifest.json`، Notebook 01.

**التشغيل**
```bash
python app.py --rebuild-data --no-serve
python -m pytest tests -q
```

**نقاط العرض:** عدم توازن الفئات، ما تم حذفه ولماذا، نسب Fake في التقسيمات (59.3% / 12.2% / 11.3%)،
ولماذا الدقة وحدها مضللة.

---

## الشخص 2 — Embedding (التصويت: 1)

**الملفات:** `notebooks/02_embeddings.ipynb`، `src/encoding.py`، `src/sbert_svm.py`، `results/embeddings/`.

**المهام**
1. تدريب Word2Vec على كوربوس التدريب ومقارنة المتوسط العادي مع المتوسط الموزون بـ TF-IDF.
2. تحميل GloVe 100d وSentence-BERT (`all-MiniLM-L6-v2`) وبناء متجهات المقالات.
3. تدريب مصنّفات بسيطة على كل تمثيل ومقارنة Accuracy/F1/ROC-AUC/MCC.
4. بناء ترميز TF-IDF للكلمات والحروف المستخدم في الـ Baseline، وموديل SBERT + SVM المعاير.
5. شرح اختيار العتبة على Validation فقط، والتحقق من الـ cache عبر fingerprint.

**المخرجات:** `results/embeddings/results_summary.csv`، `models/sbert_svm.joblib`،
`models/sbert_svm_metrics.json`، Notebook 02.

**التشغيل**
```bash
python -m src.sbert_svm --reuse-existing-embeddings
```

**نقاط العرض:** Word2Vec مقابل GloVe مقابل SBERT، ولماذا التمثيلات السياقية أقوى، والفرق بين تجربة
التمثيل والموديل المستخدم في الموقع.

---

## الشخص 3 — RNN MODEL 1 (التصويت: 2)

**الملفات:** `notebooks/03_rnn_models.ipynb`، `results/rnn/results_part1.csv`.

**المهام**
1. بناء خط المفردات والتسلسلات المشترك (300 توكن، مصفوفة Word2Vec).
2. تدريب **Simple RNN** مع Early Stopping وclass weights.
3. تسجيل عدد المعاملات، epochs، زمن التدريب، Validation F1، ومقاييس الاختبار.
4. رسم منحنيات الخسارة وتحليل الأخطاء (FP/FN).
5. مقارنة مع Stacked RNN وشرح مشكلة vanishing gradient.

**المخرجات:** صف نتائج Simple RNN وتحليل الأخطاء داخل Notebook 03.

**التشغيل:** افتح `notebooks/03_rnn_models.ipynb` ثم Run All (يكتب `results/rnn/results_part1.csv`).

**نقاط العرض:** ما هو hidden state، ولماذا ينسى RNN البسيط السياق الطويل، والفرق بين Validation وTest.

---

## الشخص 4 — RNN MODEL 2 (التصويت: 2)

**الملفات:** `notebooks/03_rnn_models.ipynb`، `src/birnn.py`، `models/best_model.pt.zip`،
`models/birnn_meta.json`.

**المهام**
1. تدريب **Stacked RNN (طبقتان)** ومقارنته بـ Simple RNN.
2. الحفاظ على إمكانية تشغيل BiRNN القديم عبر `src/birnn.py` (PyTorch)، مع توثيق أن التطبيق
   لا يحمّله عمدًا ليبقى خفيفًا.
3. بناء جدول المقارنة ورسم الدقة حسب طول المقال.
4. التأكد من عدم خلط نتائج RNN مع نتائج LSTM.

**المخرجات:** نتائج Stacked RNN، جدول المقارنة، ملاحظات BiRNN.

**التشغيل:** Notebook 03، و`python -m pytest tests -q` للتأكد أن التطبيق يتجاهل checkpoint الخاص بـ BiRNN.

**نقاط العرض:** Stacked مقابل Simple، ولماذا الطبقة الإضافية لم تحسّن Test F1 تلقائيًا، ولماذا
BiRNN تجربة فقط وليس ضمن التطبيق.

---

## الشخص 5 — LSTM والتقييم (التصويت: 2)

**الملفات:** `src/train.py`، `notebooks/04_lstm_model.ipynb`، `models/lstm_model.keras`،
`models/vocab.json`، `models/metrics.json`، `results/plots/`.

**المهام**
1. بناء LSTM المدمج: `Embedding(64) → SpatialDropout → LSTM(48) → Dense(24) → sigmoid`.
2. استخدام class weights وEarly Stopping و`ReduceLROnPlateau`، والتدريب على التقسيم الزمني.
3. تنفيذ **Temperature Scaling** واختيار العتبة على Validation فقط.
4. تقييم مرة واحدة على Test: Accuracy، Balanced Accuracy، Macro-F1، F1، ROC-AUC، PR-AUC،
   Brier، MCC، Confusion Matrix، epochs، زمن التدريب.
5. إنتاج `lstm_loss.png` و`roc.png` وشرح overfitting والمعايرة.

**المخرجات:** `models/lstm_model.keras`، `models/vocab.json`، المقاييس في `models/metrics.json`،
`results/final_results.csv`، الرسومات.

**التشغيل**
```bash
python app.py --retrain --epochs 15 --no-serve
python -m pytest tests -q
```

**نقاط العرض:** لماذا LSTM أفضل من RNN البسيط، تأثير عدم توازن الفئات (Fake ≈ 11% في Test)،
ولماذا نعرض Macro-F1 وMCC وليس Accuracy فقط، وخطوة المعايرة والعتبة.

---

## الشخص 6 — الورقة والتحسين والدلالة الإحصائية (التصويت: 2)

**الملفات:** `research_paper/paper/` (PDFs + `PAPER_STRUCTURE.md`)، `research_paper/paper_replication.py`،
`research_paper/notebooks/05_research_paper_2026.ipynb`، `research_paper/results/`،
`src/improved_svm.py`، `docs/architecture.png`، `docs/paper_improvement.png`.

**المهام**
1. قراءة وعرض الورقة: **Dell'Oglio et al., “An Experimental Comparison of the Most Popular Approaches
   to Fake News Detection”, Information Sciences 2026** (arXiv:2603.25501).
2. إعادة تنفيذ بروتوكول ISOT: تقسيم طبقي 60/20/20، مقياس F1، وهايبرباراميترات LR/SVM/NB من الورقة.
3. تنفيذ Ablation: كلمات cased ← + خصائص أسلوبية ← **Char n-gram TF-IDF (cased)** ← دمج العروض.
4. اختيار التحسين على Validation فقط، ثم تقييم واحد على Test، مع McNemar وBootstrap 95% CI و5 Seeds.
5. دمج الفائز (`src/improved_svm.py`) في خط المشروع الزمني وفي التطبيق.
6. الشرح بصدق أن ISOT سهلة، وأن نتائج الورقة تنهار عبر datasets أخرى؛ الدقة العالية إشارة أسلوب/أثر
   وليست التحقق من الحقائق.

**المخرجات:** `research_paper/results/replication_results.csv`، `significance.json`، `seed_runs.csv`،
`seed_summary.csv`، `f1_comparison.png`، Notebook 05، `models/improved_svm.joblib`،
`models/improved_svm_metrics.json`، `docs/paper_improvement.png`.

**التشغيل**
```bash
python research_paper/paper_replication.py
python research_paper/paper_replication.py --seeds 43 44 45 46
python -m src.improved_svm
```

**نقاط العرض:** معمارية الورقة والمجموعات الأربع للتجارب، ولماذا نقارن على نفس التقسيم، والتغيير الواحد
(Character n-grams مع الحفاظ على الحالة)، والفجوة بين Validation/Test، والاختبارات الإحصائية، والحدود.

---

## الشخص 7 — Deployment (التصويت: 1)

**الملفات:** `app.py`، `index.html`، `src/recommender.py`، `src/chatbot.py`، `src/demo_data.py`، `tests/test_core.py`، `tests/test_chatbot.py`.

**المهام**
1. Flask API: `/api/health`، `/api/metrics`، `/api/sample`، `/api/predict`، `/api/recommendations`، `/api/chat`.
2. تحميل كل الموديلات المتاحة، واختيار الموديل الأساسي بأفضل Validation Macro-F1، وعرض احتمالات
   كل موديل وعتباته وكلماته/حروفه المؤثرة وتحذير الاختلاف.
3. بناء واجهة مستقلة: إدخال المقال، ختم الحكم، الأشرطة، التفسير، الأخبار المشابهة، جدول المقاييس،
   وحالات الخطأ.
4. التوصيات: TF-IDF (bigram) + SBERT cosine عند وجود cache موثّق.
5. لوحة محادثة ظاهرة دائمًا أعلى المجال الرئيسي (مع زر دائري مختصر أسفل اليمين) متصلة بـ `/api/chat`: قواعد + استرجاع TF-IDF من أسئلة المشروع + إطار جلسة ("المزيد" / "لماذا؟") + سياق آخر تحليل ("اشرح آخر تحليل")، عربي وإنجليزي، تدعم الوضع الليلي والجوال، بدون LLM ولا تخزين على الخادم.
6. اختبار التطبيق من البداية للنهاية والتأكد من عمله عند غياب أي موديل أو cache.

**المخرجات:** تطبيق يعمل على `http://127.0.0.1:5057`، استجابات API، اختبارات ناجحة (83)، تعليمات README.

**التشغيل**
```bash
python app.py
python -m pytest tests -q
```
ثم: تحميل مقال اختبار عشوائي ← Analyze ← فحص الحكم والموديلات؛ Find similar news ← فحص القائمة؛
استخدم لوحة المحادثة أعلى المجال الرئيسي (أو اضغط الزر الدائري المختصر) ← اسأل "How accurate is the model?" ← "tell me more" ← "Explain my last analysis"
← اسأل بالعربية "ما هي الدقة؟". أو شغّل `python -m src.chatbot "ما هي الدقة؟"`.

**نقاط العرض:** تشغيل بأمر واحد، ولماذا نعرض احتمالات معايرة وتحذيرات، ولماذا لا يوجد Collaborative
Filtering (بيانات ISOT لا تحتوي تفاعلات مستخدمين)، وكيف يرتبط المشروع بدروس Recommender Systems،
وكيف ترتبط لوحة المحادثة في الصفحة بدرس Chatbots (قواعد ← استرجاع TF-IDF ← إطار جلسة ← إجابة موثقة من
الأسئلة أو آخر نتيجة، وليس LLM حرًا).

---

## الجدول الزمني المقترح

| الأسبوع | العمل | المسؤول |
|---|---|---|
| 1 | فحص البيانات والتنظيف والتقسيم وNotebook 01 | الشخص 1 + مراجعة الجميع |
| 2 | Embeddings وSBERT + SVM وSimple/Stacked RNN | الأشخاص 2 و3 و4 |
| 3 | تدريب LSTM والمعايرة وإعادة الورقة والتحسين | الشخصان 5 و6 |
| 4 | التطبيق والاختبارات والمخططات والتقرير والتدريب على العرض | الشخص 7 + الجميع |

## ترتيب العرض (10–12 دقيقة)

1. **الشخص 1** — المشكلة والبيانات والتسريب والتقسيم (دقيقتان)
2. **الشخص 2** — التمثيلات وSBERT + SVM (1.5 دقيقة)
3. **الشخصان 3–4** — موديلات RNN والمقارنة (دقيقتان)
4. **الشخص 5** — معمارية LSTM والمعايرة والنتائج (دقيقتان)
5. **الشخص 6** — الورقة والتحسين والدلالة والحدود (3 دقائق)
6. **الشخص 7** — عرض حي للتطبيق والـ API (1.5 دقيقة)

## معايير الإنجاز

- [ ] `python app.py` يفتح التطبيق وتُحمّل كل الموديلات المتاحة دون أخطاء.
- [ ] `python -m pytest tests -q` ينجح.
- [ ] `models/metrics.json` يحتوي Baseline وLSTM وSBERT + SVM والـ SVM المحسّن.
- [ ] `research_paper/results/` يحتوي إعادة التنفيذ والدلالة ونتائج الـ seeds.
- [ ] مخططا المعمارية موجودان في التقرير.
- [ ] ملفات `lesson_demos/` الثلاثة تعمل (اختياري كعرض إضافي لتغطية دروس NLP2).
- [ ] كل شخص يشرح ملفاته وقرارًا تصميميًا واحدًا وحدًا واحدًا.
- [ ] التقرير يكرر الحد الصادق: نتائج ISOT إشارة أسلوب/أثر وليست التحقق من الحقائق.
