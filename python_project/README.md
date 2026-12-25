# Fake News Detector

المشروع بيحلل أسلوب كتابة الأخبار الإنجليزية باستخدام بيانات ISOT. النتيجة تقدير من الموديل، والتحقق من الخبر محتاج مراجعة المصادر.

## التشغيل على VS Code

افتح فولدر المشروع بالكامل واختار Python 3.12 من **Python: Select Interpreter**. على جهاز جديد ثبّت إضافتي Python وPython Debugger وشغّل الأمر ده في التيرمنال.

```sh
python -m pip install -r python_project\requirements.txt
```

اضغط **F5** واختار **Fake News Detector**. المتصفح هيفتح على [localhost:5098](http://127.0.0.1:5098) بعد التحميل. أو شغّل من جذر المشروع `python app.py` وافتح [localhost:5097](http://127.0.0.1:5097). أول تشغيل على جهاز جديد محتاج إنترنت لتنزيل بيانات NLTK ونسخة SBERT. مفيش تدريب عند فتح الموقع.

## ملفات العرض والمناقشة

استخدم ملفات Notebook السبعة المرقمة فقط من داخل `notebooks/`:

| الملف | الجزء |
|---|---|
| `preprocessing.ipynb` | Preprocessing |
| `embedding.ipynb` | TF-IDF, Logistic Regression, SBERT + SVM, Character TF-IDF + SVM |
| `rnn.ipynb` | RNN presentation component (not loaded by the live app) |
| `lstm.ipynb` | LSTM |
| `chatbot.ipynb` | Hybrid FAQ chatbot |
| `recommendation.ipynb` | Content-based and collaborative recommendations |
| `ranked_list.ipynb` | Boolean search, inverted index, Cosine and Jaccard ranking |

هذه الملفات للعرض وفهم الكود فقط. تشغيل الموقع يعتمد على ملفات Python والموديلات المحفوظة، ولا يتطلب تشغيل أو تدريب أي Notebook.

## معالجة فرط التعلّم وإعادة التدريب

البيانات الأصلية موجودة في `data\ISOT`. شغّل من جذر المشروع:

```powershell
python experiments\retrain_char_svm.py
```

السكربت يزيل المقالات المتطابقة، ويحجز فئة `News` من Fake وفئة `worldnews` من True للاختبار النهائي؛ لا تدخل هذه الفئات في التدريب. كما يمنع توزيع العناوين المتكررة بين المجموعات. يختار قيمة `C` على التحقق، ويحسب TF-IDF من التدريب فقط، ويعاير الاحتمالات على مجموعة منفصلة؛ الاختبار النهائي لا يشارك في الاختيار. الموديل الناتج هو `python_project\models\improved_svm_subject_holdout.joblib`، والنتائج والأمثلة في `python_project\models\char_svm_subject_holdout_metrics.json` و`python_project\models\char_svm_subject_holdout_test.csv.gz`. الموقع يستخدم الموديل الجديد تلقائيًا عند اكتمال الملفات الثلاثة، ويظل الموديل السابق محفوظًا كخيار رجوع.

كان التقييم القديم يحتوي فرقًا كبيرًا في نسب الفئات بين التدريب (59.3% مزيف) والتحقق والاختبار (قرابة 12%). والتقسيم العشوائي حتى بعد موازنة الفئات أعطى نتيجة شبه مثالية؛ لذلك أضفنا اختبار تغيير موضوع بحجز فئات كاملة بدل الادعاء أن التكرارات وحدها تفسر النتيجة. `subject` في ISOT تصنيف موضوع، وليس اسم ناشر؛ لذلك يظل هذا فحص ضغط داخل الداتاست ولا يثبت دقة أخبار حقيقية أو تعميمًا على مصادر جديدة. وسوم ISOT هي تسميات المصدر وليست تدقيقًا مستقلًا للحقائق.

جرّب **Load random test article** ثم **Analyze article**. اسأل الشات `What did I enter?` أو `What is LSTM?` وبعدها «دقته كام؟». ابحث عن `election AND vote` واحفظ خبر واضغط **Recommend articles**. البحث والترشيحات بيستخدموا أول 600 حرف. كل تبويب بيمثل جلسة، وحفظ أخبار مشتركة مع أخبار مختلفة في جلستين بيتيح الترشيح التعاوني بعد طلب الترشيحات من كل جلسة.

## تجربة البونص · أكتوبر 2026

[شرح عربي في ٣ صفحات](../bonus.pdf) يشمل المعمارية، التعديل، النتائج، وفحص ثقة الموديل الأساسي. شغّل `python -m python_project.embedding --audit` لإعادة فحص مجموعة الاختبار الأصلية وبعد تحويل الحروف لصغيرة. وضع Balanced بيغيّر طريقة اختيار مثال العرض فقط.

[نص الورقة PDF](https://www.jetir.org/papers/JETIR2610090.pdf) · [صفحة النشر](https://www.jetir.org/view?paper=JETIR2610090)

L. Malarvizhi, *A Leakage-Controlled Hybrid Word-Character TF-IDF Framework for Explainable Fake News Detection*, JETIR 13(10), a890–a893. راجع القسمين 3.3 و3.4. الورقة بتقترح نموذج هجين وبتقارنه ببدائل على ISOT.

- **الأصل** — بنستخرج TF-IDF للكلمات المفردة وأزواج الكلمات، وبالتوازي بنستخرج TF-IDF لمقاطع من 3 إلى 5 حروف. بندمج الفرعين وندخّلهم لنفس الـLinear SVM.
- **تعديلنا** — أضفنا فرع ثالث قبل الدمج. بيحسب نسب الكلمات المكتوبة بحروف كبيرة، والكلمات اللي بتبدأ بحرف كبير، وتكرار ! و؟ الإنجليزية وعلامة الاقتباس المزدوجة بالنسبة لعدد الكلمات، ونسبة الأرقام للحروف. الفكرة إن بعض إشارات الأسلوب بتضيع لما نحوّل الكلمات لحروف صغيرة.
- **القياس** — استخدمنا أول 600 حرف من 10,000 خبر من بيانات المشروع بعد إزالة التكرارات المطابقة. التقسيم طبقي ببذرة 42. التدريب 6,800، والتحقق 1,200، والاختبار 2,000. ضبطنا TF-IDF وStandardScaler على التدريب بس. اخترنا وزن الفرع 0.2 من 0.05 و0.2 و1.0 بأعلى Macro F1 على التحقق. ثبّتنا C=1 في النسختين.

| النسخة المحلية | Accuracy | Macro F1 | أخطاء |
|---|---:|---:|---:|
| فرعان | 98.70% | 98.69% | 26 |
| ثلاثة فروع | 99.45% | 99.44% | 11 |

التعديل صحّح 19 توقع وغلط في 4 كانت صح. التحسن الصافي 15 خبر، أي 0.75 نقطة مئوية. الدقة المنشورة 99.81% على 7,819 خبر اختبار مختلفين. التجربة المحلية بتقيس تأثير الفرع الجديد فقط، وممكن يكون أسلوب مصدر الخبر سبب في النتيجة. مفيش دليل على التعميم لمصادر جديدة.

شغّل `python -m python_project.embedding` لتكرار تجربة البونص. شغّل `python -m python_project.embedding --section` لو عايز تمرين Naive Bayes وLogistic Regression. التجربتين منفصلتين عن توقعات الموقع ومش بيغيّروا الأوزان المحفوظة.

ملاحظة: أرقام `bonus.pdf` و`python_project\models\metrics.json` توثّق التجارب/الموديلات السابقة، وليست قياسًا للموديل الجديد. نتيجة الموديل الذي يستخدمه الموقع الآن موجودة في `python_project\models\char_svm_subject_holdout_metrics.json`.

## Model-to-notebook map

- **TF-IDF + Logistic Regression:** `notebooks/embedding.ipynb`.
- **SBERT + SVM:** `notebooks/embedding.ipynb`.
- **Character TF-IDF + SVM:** `notebooks/embedding.ipynb`; the current subject-held-out training/evaluation procedure is in `experiments/retrain_char_svm.py`.
- **RNN presentation component:** `notebooks/rnn.ipynb` (separate from the live prediction pipeline).
- **LSTM:** `notebooks/lstm.ipynb`.
- **Text preprocessing:** `notebooks/preprocessing.ipynb`.
- **Chatbot:** `notebooks/chatbot.ipynb`.
- **Recommendation:** `notebooks/recommendation.ipynb`.
- **Ranked search / Information Retrieval:** `notebooks/ranked_list.ipynb`.

The seven notebook filenames above are the actual files under `python_project/notebooks/`; they do not have numeric prefixes.


## توزيع مسؤوليات الفريق (7 أعضاء)

| العضو | المسؤولية | Notebook | Python module |
|---|---|---|---|
| Member 1 | Preprocessing | `preprocessing.ipynb` | `preprocessing.py` |
| Member 2 | Embedding & Research Model (Primary) | `embedding.ipynb` | `embedding.py` |
| Member 3 | RNN presentation component (separate from live app) | `rnn.ipynb` | `rnn.py` |
| Member 4 | LSTM | `lstm.ipynb` | `lstm.py` |
| Member 5 | Chatbot | `chatbot.ipynb` | `chatbot.py` |
| Member 6 | Recommendation System | `recommendation.ipynb` | `recommendation.py` |
| Member 7 | Ranked List / Information Retrieval | `ranked_list.ipynb` | `ranked_list.py` |

## خريطة الموديلات والـComponents

| Model / Component | Notebook |
|---|---|
| Text cleaning, tokenization, stopwords, stemming, lemmatization | `preprocessing.ipynb` |
| TF-IDF, Character N-grams, Linear SVM, Research Paper Extension | `embedding.ipynb` |
| RNN presentation component, Embedding Layer, Hidden States, Sequence Classification | `rnn.ipynb` |
| LSTM gates and Cell State | `lstm.ipynb` |
| FAQ, Rule-based Responses, Retrieval Chatbot | `chatbot.ipynb` |
| Content-Based and Collaborative Filtering | `recommendation.ipynb` |
| Boolean Retrieval, Inverted Index, TF-IDF Ranking, Cosine and Jaccard | `ranked_list.ipynb` |

## أجزاء التطبيق المشتركة

| Component | Files |
|---|---|
| Model Evaluation | `app.py` + `web/app.js` |
| Model Loading / Prediction API | `app.py` |
| Website Interface | `web/index.html` |
| Website Styling | `web/styles.css` |
| API Integration | `app.py` |
| Model Weights / Evaluation Artifacts | `python_project/models/` |

## اختيار الموديلات للمناقشة

التطبيق المباشر يستخدم **LSTM** والموديل الأساسي **Character TF-IDF + Linear SVM**. قسم RNN موجود في Notebook منفصل للشرح والعرض، وليس جزءًا من موديلات التنبؤ الحية. المقارنة البحثية الأساسية تكون بين تطبيق الـSVM المبني على الورقة البحثية والنسخة المطوّرة في المشروع، وتُشرح بالكامل في `embedding.ipynb`.

التطبيق المباشر يحمّل الموديل المحفوظ `best_model.pt.zip` مع `birnn_vocab.json` ويعرضه باسم **Bidirectional Simple RNN** كموديل ثالث بجانب LSTM وCharacter TF-IDF + SVM. تظهر نتيجة كل موديل مع كل تحليل. لا توجد حالياً مقاييس اختبار إجمالية محفوظة لهذا الموديل، لذلك تظهر Accuracy وMacro F1 على أنها غير مسجلة بدلاً من اختلاق أرقام.

## هيكل العرض النهائي

```text
FakeNews/
├── data/
│   └── ISOT/
├── python_project/
│   ├── models/
│   ├── notebooks/
│   │   ├── preprocessing.ipynb
│   │   ├── embedding.ipynb
│   │   ├── rnn.ipynb
│   │   ├── lstm.ipynb
│   │   ├── chatbot.ipynb
│   │   ├── recommendation.ipynb
│   │   └── ranked_list.ipynb
│   ├── preprocessing.py
│   ├── embedding.py
│   ├── rnn.py
│   ├── lstm.py
│   ├── chatbot.py
│   ├── recommendation.py
│   └── ranked_list.py
├── web/
├── app.py
├── README.md
└── Architecture_Images/
```
