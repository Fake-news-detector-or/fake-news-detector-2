# Fake News Detector

المشروع بيحلل أسلوب كتابة الأخبار الإنجليزية باستخدام بيانات ISOT. النتيجة تقدير من الموديل، والتحقق من الخبر محتاج مراجعة المصادر.

## التشغيل على VS Code

افتح فولدر المشروع بالكامل واختار Python 3.12 من **Python: Select Interpreter**. على جهاز جديد ثبّت إضافتي Python وPython Debugger وشغّل الأمر ده في التيرمنال.

```sh
python -m pip install -r requirements.txt
```

اضغط **F5** واختار **Fake News Detector**. المتصفح هيفتح على [localhost:5098](http://127.0.0.1:5098) بعد التحميل. لو شغّلت `python app.py` مباشرة افتح [localhost:5097](http://127.0.0.1:5097). أول تشغيل على جهاز جديد محتاج إنترنت لتنزيل بيانات NLTK ونسخة SBERT. مفيش تدريب عند فتح الموقع.

## تقسيمة المناقشة

| الملف | المهمة |
|---|---|
| preprocessing.py | تنظيف الخبر وLemmatization للموديلات وStemming للبحث |
| embedding.py | TF-IDF وLogistic Regression وSBERT وتجربة البونص |
| rnn.py | BiRNN وترجمة عبارات النتيجة باستخدام GRU وAttention |
| lstm.py | تجهيز المدخلات وتوقع LSTM وتقييم عينة اختبار |
| ranked_list.py | Inverted index وAND وOR وNOT والترتيب بـCosine أو Jaccard |
| recommendation.py | ترشيحات حسب المحتوى واختيارات التبويبات المتشابهة |
| chatbot.py | أسئلة المشروع وشرح آخر نتيجة وتذكّر الموديل، ومعاه app.py وindex.html للتشغيل والواجهة |

جرّب **Load random test article** ثم **Analyze article**. اسأل الشات `What did I enter?` أو `What is LSTM?` وبعدها «دقته كام؟». ابحث عن `election AND vote` واحفظ خبر واضغط **Recommend articles**. البحث والترشيحات بيستخدموا أول 600 حرف. كل تبويب بيمثل جلسة، وحفظ أخبار مشتركة مع أخبار مختلفة في جلستين بيتيح الترشيح التعاوني بعد طلب الترشيحات من كل جلسة.

## تجربة الورقة

استخدمنا تجربة واحدة على ISOT من [Dell’Oglio et al. (2026)](https://doi.org/10.1016/j.ins.2026.123407). ثبّتنا LinearSVC وغيّرنا تمثيل الكلمات لمقاطع حروف بطول 3–5 مع الاحتفاظ بحالة الحروف. [نتائج المشروع الأصلي](https://github.com/Fake-news-detector-or/fake-news-detector-2/blob/original-project/research_paper/results/replication_results.csv) أظهرت ارتفاع F1 من 0.9824 إلى 0.9981 على تقسيمة 60/20/20. أرقام الموقع من تقسيمة زمنية مختلفة.

تشغيل `python embedding.py` اختياري وبيحتاج وقت وذاكرة لإعادة التجربة ومقارنة Naive Bayes وLogistic Regression. مش بيغيّر الموديلات المحفوظة. الترجمة تجربة تعليمية على أربع عبارات فقط. النسخة الأصلية والتقارير موجودة في [original-project](https://github.com/Fake-news-detector-or/fake-news-detector-2/tree/original-project).
