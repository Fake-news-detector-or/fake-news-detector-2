# The 2026 Paper and Our Improvement — Explained Simply

> **One sentence:** The paper compares 12 fake-news detection methods fairly on 10 datasets, and our project copies its ISOT experiment and improves one simple part of it.

| Question | Short answer |
|---|---|
| What is the paper? | Dell'Oglio, Bondielli, Marcelloni, Passaro (2026), *An Experimental Comparison of the Most Popular Approaches to Fake News Detection*, Information Sciences (arXiv:2603.25501) |
| What does it test? | 12 approaches (classic ML, deep learning, BERT-style transformers, LLMs, one cross-domain method) on 10 fake-news datasets |
| Main finding | Scores are very high **inside one dataset** (ISOT ≈ 0.99) but fall to about **0.50** on a different dataset |
| Our part of the paper | ISOT dataset, TF-IDF + linear classifiers (the same pipeline as our Text Classification lesson) |
| Our improvement | Keep capital letters and use **character n-grams** in TF-IDF instead of lower-cased words |
| Result on the same split | F1 **0.9824 → 0.9981**; mistakes **122 → 13** (test size 7,718) |
| Honest limit | This is an **in-domain** gain. It still detects writing style, not truth. |

---

## 1. What is fake-news detection here?

The computer receives only the article text and must choose one label:

- `1 = Fake`
- `0 = Real`

This is called **binary text classification** — one of the topics in our Text Classification lesson. The model never searches the internet and never checks facts. It learns patterns from labelled examples, such as which words, punctuation marks, or writing habits often appear in the training fake news.

**Simple analogy:** it is like learning to recognise a friend's handwriting. You can become very good at saying "my friend wrote this", even though you cannot prove whether the sentence is true.

---

## 2. Why did the authors write this paper?

Many papers say "our model gets 99% accuracy on fake news", but they use:

- different datasets,
- different train/test splits,
- different metrics (accuracy, precision, recall, F1),
- different preprocessing and tuning budgets.

So their numbers cannot really be compared. The 2026 paper's goal is to put **many popular methods on the same playing field**: same datasets, same 60/20/20 split, same metric (F1), same tuning rules. Then we can finally ask: *which methods are really better, and do they work on a new dataset?*

The paper's "architecture" is therefore not one neural network. It is an **evaluation pipeline**:

```
Text article ──► Preprocessing ──► Feature representation ──► Model ──► Real / Fake
                                        │
                    ┌───────────────────┼────────────────────┐
                    │                   │                    │
               TF-IDF words         Word2Vec            BERT tokens
                    │                   │                    │
             LR / SVM / Naive Bayes   CNN / BiLSTM      CNN-BERT / BERT / DeBERTa
```

Plus LLMs that receive a prompt without extra training, and a cross-domain method.

---

## 3. The dataset: ISOT

Our dataset is **ISOT** (Fake.csv + True.csv), the same one the paper uses. It contains political/news-style articles. In the raw data, real articles come mostly from Reuters and fake ones from other websites. After removing duplicates, very short or invalid articles, and source-leaking text (for example "(Reuters)" at the start), we keep **38,586 articles**:

| Class | Count after cleaning |
|---|---:|
| Real (0) | 21,194 |
| Fake (1) | 17,392 |

**Why remove "(Reuters)" and datelines?** If every real article starts with "(Reuters)" and no fake article does, a model can get almost 100% by just spotting that word. That is **leakage**: it solves a shortcut, not the task. Our cleaned data is harder and fairer than raw ISOT.

**Why the paper says ISOT is "easy":** real and fake articles differ a lot in topic, vocabulary, formatting, and source style. A model trained on ISOT can get 99% by learning "Reuters-style writing" vs "tabloid-style writing". That does not mean it can detect false information anywhere.

---

## 4. How the paper works (the four experiments)

The paper tests 12 approaches:

- **Traditional machine learning:** Logistic Regression, Linear SVM, Naive Bayes — these use TF-IDF features.
- **Deep learning from scratch:** CNN and BiLSTM on Word2Vec embeddings, plus CNN-BERT on BERT embeddings.
- **Fine-tuned transformers:** cased BERT and DeBERTa.
- **LLMs:** used zero-shot / few-shot with prompts.
- **Cross-domain method:** MERMAID (designed to transfer across datasets).

They test them in four experiment groups, which is the heart of the paper:

| Group | Train on | Test on | The question it answers |
|---|---|---|---|
| **E1 — Dataset-specific** | one dataset | the same dataset | Can the model learn this dataset? |
| **E2 — Cross-dataset** | one dataset | a different dataset | Does it still work on new data? |
| **E3 — Mixed-training** | all datasets mixed | one dataset | Does training on more data help? |
| **E4 — Leave-one-dataset-out** | 9 datasets | the 10th, unseen dataset | Does it truly generalise? |

Their protocol: **60% train / 20% validation / 20% test**, F1 as the main metric, hyper-parameters tuned on validation only, neural models repeated over 5 seeds.

### What they found on ISOT (Table 5 of the paper, raw ISOT)

| Model | F1 reported by the paper |
|---|---:|
| Logistic Regression | 0.99 |
| SVM | 0.99 |
| Naive Bayes | 0.96 |
| CNN | 0.96 |
| BiLSTM | 0.97 |
| CNN-BERT | 0.99 |
| BERT (cased) | 1.00 |
| DeBERTa | 1.00 |

Inside ISOT almost everything works. But the paper's most important result is **E2/E4**: when a model trained on one dataset is tested on another, the median F1 falls to roughly **0.50–0.54** — close to random guessing for two balanced classes.

**The lesson:** high accuracy on one dataset mostly proves you learned that dataset's *style and source artefacts*. That is why the paper warns that ISOT "contains strong, dataset-specific artifacts".

### The paper's limitations (good exam points)

- Only English, text-only; no images, links, social context, or publication metadata.
- No control for time: train and test come from the same period.
- Labels are simplified to Real/Fake; different datasets define "fake" differently.
- LLMs may have seen similar articles during pre-training.
- No LLM-generated fake news.

---

## 5. Our improvement: one simple idea

The paper itself explains that it uses **cased BERT** (capital letters kept) because "capitalization can be a relevant signal for fake news detection".

But its TF-IDF baseline uses scikit-learn's default:

```python
TfidfVectorizer()   # lowercase=True, word tokens only
```

It throws away capital letters and punctuation! Our idea follows directly from the paper's own observation:

> **Change only the TF-IDF feature view: keep case and use character n-grams (3–5 characters) instead of whole lower-cased words.**

```python
# Paper-style baseline (word TF-IDF, lower-cased)
TfidfVectorizer()

# Our improvement (one structural change)
TfidfVectorizer(
    analyzer="char_wb",      # look at character pieces inside word boundaries
    ngram_range=(3, 5),      # 3, 4, or 5 characters long
    lowercase=False,         # keep capital letters
    min_df=3,                # ignore very rare pieces
    max_features=200_000,    # keep the table a manageable size
    sublinear_tf=True,       # repeated counts matter a little less
)
```

Then we keep the **same classifier** (Linear SVM from the Text Classification lesson) and the **same evaluation rules**. Only the "eyes" of the model change.

### Why would this help?

- **Capital letters matter:** "SHOCKING!!!" vs "Shocking" vs "shocking" are different character patterns.
- **Punctuation matters:** `!!!`, `???`, quotes, and `...` survive as features; word tokenizers often drop or separate them.
- **Morphology and typos:** character pieces like `ing`, `tion`, `!!`, or misspellings are shared across related words.
- **More statistical strength:** "government", "governments", "governmental" share many character pieces.

**Analogy:** word TF-IDF reads the article as a bag of dictionary words. Character n-grams read it more like handwriting: letter shapes, capitals, and punctuation marks all become visible.

### How we checked the gain fairly

1. Same cleaned data and same 60/20/20 split (seed 42) as the replicated paper protocol.
2. Tune C only on the **validation** split, never on test.
3. Evaluate once on the untouched **test** split.
4. Compare with McNemar's test and a paired bootstrap 95% confidence interval.
5. Repeat with 5 different split seeds (42–46) and check the mean ± std.

### Results (same split, test = 7,718 articles, seed 42)

| Variant (all use Linear SVM) | Test accuracy | Test F1 | Test errors |
|---|---:|---:|---:|
| Paper LR (lower-cased word TF-IDF) | 0.9841 | 0.9823 | ≈123 |
| **Paper SVM (lower-cased word TF-IDF)** | **0.9842** | **0.9824** | **122** |
| Paper Naive Bayes (word TF-IDF) | 0.9328 | 0.9260 | ≈519 |
| Ours: cased word 1–2 grams + sublinear TF | 0.9940 | 0.9934 | 46 |
| Ours: cased words + 10 stylometric features | 0.9968 | 0.9964 | 25 |
| **Ours: cased character n-grams (3–5)** | **0.9983** | **0.9981** | **13** |
| Ours: cased character TF-IDF + Logistic Regression | 0.9981 | 0.9978 | 15 |
| Ours: word + style + char (weight 0.4) | 0.9973 | 0.9970 | 21 |
| Ours: word + style + char (weight 0.7) | 0.9979 | 0.9977 | 16 |

> **Even simpler check:** `simple_paper_demo.py` uses the same classifier (`LinearSVC(C=1)`) for both models and
> changes only the vectorizer. On the same split it gets: baseline **F1 0.9840, accuracy 0.9856, 111 errors**;
> our improvement **F1 0.9984, accuracy 0.9986, 11 errors** — 100 fewer mistakes. Run it with
> `python simple_paper_demo.py` (about 2 minutes).

Against the paper-style SVM on the same split:

- F1 gain: **+0.0157**
- 95% bootstrap CI: **[+0.0127, +0.0189]**
- McNemar's exact test: **p ≈ 9.2 × 10⁻²⁹**
- Articles only the baseline got right: **4** · articles only our model got right: **113**

And when we repeated the four SVM variants over 5 split seeds (42–46), the mean test F1 was:

| Model | Mean test F1 ± std (5 seeds) |
|---|---:|
| Paper SVM (word TF-IDF) | 0.9817 ± 0.0018 |
| Ours: cased word TF-IDF | 0.9934 ± 0.0008 |
| Ours: cased word + style | 0.9959 ± 0.0009 |
| **Ours: cased character TF-IDF** | **0.9985 ± 0.0006** |

> The full 5-seed table is saved in `research_paper/results/seed_summary.csv`; the script is `research_paper/paper_replication.py`.

**Notice something interesting:** the combined word + style + character model was *more complicated* but slightly **worse** than character n-grams alone. More features are not automatically better — this is a great point for the discussion.

In the main web app's chronological 70/15/15 split (a different, harder test), the same improved model gets **accuracy 0.9984, macro-F1 0.9961, and only 9 mistakes out of 5,733** (vs 47 mistakes for TF-IDF + Logistic Regression and 93 mistakes for LSTM). That is why the app uses it as one of its models.

---

## 6. How can YOU improve it next?

First, use this safe workflow for **any** improvement:

```
1. Change ONE thing.
2. Choose settings using validation data only.
3. Run the test split ONCE at the end.
4. Repeat with several split seeds.
5. Report errors and an honest limitation.
```

Never try ten things on the test set and report the best one — that is cheating even if you do not mean to.

### Ideas from easiest to hardest

| # | Idea | Difficulty | What to change | What to expect |
|---|---|---|---|---|
| 1 | **Tune the character n-gram settings** | Easy | Try `ngram_range=(2,4)` or `(3,6)`, `min_df=2` or `5`, `lowercase=True` vs `False`, `C` in `{0.5, 1, 2, 4}` | Tiny changes (±0.001). Good first experiment. |
| 2 | **Add the 10 style features** | Easy–Medium | Uppercase ratio, ALL-CAPS words, `!`, `?`, quotes, digits, `...`, capitalised-word ratio, mean word length, log length | We tested it on cased words: F1 0.9934 → 0.9964. It may add a tiny gain on top of character n-grams, or add noise. Try it on validation. |
| 3 | **Analyse the remaining 13 mistakes** | Easy | Print the false positives and false negatives from the test set | Understanding errors is often worth more than a new model. Are they short articles? Advertorials? Mixed style? |
| 4 | **Try a different classifier or ensemble** | Medium | Logistic Regression, SGD, calibrated SVM, soft-voting the probability outputs | In-domain gain is likely small because character n-grams already separate ISOT well. |
| 5 | **Test on a second dataset** | Medium–Hard | Train on our cleaned ISOT, test on LIAR, FakeNewsNet, or another labelled dataset — after making labels compatible | **The most valuable improvement.** Expect a big drop (the paper predicts ~0.50–0.54). A drop proves the paper's point; a model that survives is a real scientific result. |
| 6 | **Fine-tune a cased transformer (BERT / DeBERTa)** | Hard | Needs GPU, Hugging Face, careful learning rate; keep case | Paper already reports ~1.00 on raw ISOT; may gain in-domain but does not fix domain shift, and is slow. |
| 7 | **Check claims with retrieval + evidence** | Hard / new project | Retrieve related evidence, verify the claim, return "uncertain" if no evidence (see `r2vc_2026_fact_checking.pdf` and the Recommender Systems lesson) | Actually addresses truth, not only style — but it is a much bigger project than text classification. |

### How to run the easiest experiments right now

**A) Compare character n-gram settings** — edit `simple_paper_demo.py`, change only this block, and run it again:

```python
improved_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(2, 4),      # try (2,4), (3,5), (3,6)
    lowercase=False,         # also try True to see how much case matters
    min_df=3,
    max_features=200_000,
    sublinear_tf=True,
)
```

**B) See how much capital letters help** — run the same model twice, once with `lowercase=False` and once with `lowercase=True`, and compare validation F1. Report both. That is a clean, small ablation.

**C) Inspect errors** — find the test articles your model gets wrong:

```python
pred = model.predict(X_test)
for text, true, guess in zip(x_test, y_test, pred):
    if true != guess:
        print("TRUE:", true, "PREDICTED:", guess)
        print(text[:300], "\n---")
```

**D) Read the exact experiment script** — `research_paper/paper_replication.py` contains the full protocol (tuning, McNemar, bootstrap, seeds). Run it with:

```bash
python simple_paper_demo.py                    # the 2-minute learning version
python research_paper/paper_replication.py     # seed 42, full ablation (~10 min)
```

### What would be an *honest* new contribution?

Pick one and state it clearly in the report:

1. "We checked whether capitalisation matters: cased words vs lower-cased words on the same split." (easy, clean)
2. "We tested whether character n-grams transfer to a second dataset." (strongest, medium–hard)
3. "We compared our character n-gram SVM with the project's LSTM on the same chronological split." (already partly done; explain why the classical model wins on this stylised dataset)
4. "We added an 'I don't know' option when the model's probability is uncertain, and measured how many errors it avoids." (ties to calibration and R2VC)

Avoid claiming "we beat BERT" or "we detect fake news everywhere". Our result is **in-domain on leakage-cleaned ISOT**.

---

## 7. If the teacher asks… (short answers)

**Q: What is the paper's main contribution?**
A fair benchmark: 12 methods, 10 datasets, same 60/20/20 split and F1, four experiment settings. Its warning is that high in-domain scores collapse across datasets (~0.50 F1).

**Q: What exactly did you improve?**
One thing: replaced lower-cased word TF-IDF with cased character n-gram TF-IDF, keeping the same linear SVM and the same evaluation protocol.

**Q: How do you know it is not luck?**
The test split was used once; validation selected the setting; the gain is significant (McNemar p ≈ 9×10⁻²⁹, bootstrap CI excludes zero); and the ranking held across 5 split seeds.

**Q: Why did you not just use BERT?**
The paper reports BERT ~1.00 on raw ISOT, but it is heavy and still collapses on new datasets. Our goal was a simple, explainable improvement inside the Text Classification pipeline. We also should not compare our cleaned-ISOT numbers directly with the paper's raw-ISOT numbers.

**Q: Why is your accuracy higher than the paper's 0.99?**
It is not directly comparable: the paper uses raw ISOT; we use cleaned ISOT with our own split. The fair comparison is our baseline vs our improvement on the **same** split.

**Q: Does your model detect fake news?**
No. It detects the writing style/source artefacts of this dataset. Testing on another dataset is the next step.

---

## 8. Mini glossary

| Term | Simple meaning |
|---|---|
| **TF-IDF** | A way to turn text into numbers: words that are common in one article but rare overall get high scores. |
| **Token** | A piece of text (usually a word) used as a feature. |
| **n-gram** | A sequence of *n* items. Word bigram = two words; character 3-gram = three characters. |
| **Character n-gram** | Small letter/punctuation pieces such as `" Th"`, `"the"`, `"!!!"`. |
| **Lower-casing** | Turning `SHOCKING` into `shocking`; default in TF-IDF, but destroys case information. |
| **TF-IDF + linear classifier** | The classic pipeline from the Text Classification lesson: LR, SVM, or Naive Bayes on TF-IDF vectors. |
| **SVM (LinearSVC)** | A classifier that finds a straight boundary between fake and real vectors. `C` controls how strictly it fits the training data. |
| **Validation set** | Data used to choose settings (like `C`). |
| **Test set** | Data used once at the end, to report the final score. |
| **Leakage** | When the model learns a shortcut that will not exist in real use (e.g. "(Reuters)"). |
| **F1** | Harmonic mean of precision and recall; 1.0 is perfect. |
| **Seed** | A number that fixes the random split so experiments are repeatable. |
| **McNemar's test** | A statistical test that compares two models on the same test items. |
| **Bootstrap 95% CI** | A range of likely values for the improvement, found by resampling the test set. |
| **Cross-dataset** | Train on one dataset, test on another. |

---

## 9. 30-second presentation script

> "The 2026 paper compares 12 fake-news methods on 10 datasets with one fair protocol. It finds that models get about 0.99 F1 on the same dataset, but collapse to about 0.50 on a new dataset, because ISOT rewards writing style more than truth. We replicated its TF-IDF + SVM experiment on our cleaned ISOT data. The paper itself uses cased BERT because capitalisation is a signal, but its TF-IDF baseline lower-cases the text. So we changed one thing: keep case and use character n-grams. On the same split, F1 rose from 0.9824 to 0.9981, mistakes fell from 122 to 13, and the gain was statistically significant and stable over five seeds. This is still an in-domain style improvement — the next real test is another dataset."

---

## 10. Where to look in the project

| File | What it shows |
|---|---|
| `simple_paper_demo.py` | The simplest runnable version of the experiment (one file, heavy comments) |
| `research_paper/paper_replication.py` | Full fair experiment: tuning, seeds, McNemar, bootstrap |
| `research_paper/results/replication_results.csv` | All ablation numbers |
| `research_paper/results/significance.json` | McNemar test and bootstrap CI |
| `research_paper/results/seed_summary.csv` | Mean ± std over the 5 split seeds |
| `research_paper/results/f1_comparison.png` | Bar chart of the seed results |
| `research_paper/paper/delloglio_2026_fake_news_comparison.pdf` | The downloaded paper |
| `src/improved_svm.py` | The same improvement used inside the Flask web app |
