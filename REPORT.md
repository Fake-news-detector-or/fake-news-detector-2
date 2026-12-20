# Fake News Detection on ISOT — Final Report

**Course:** NLP2 — *Natural Language Processing: From Language to Information* (DS411), 4th Year, 2026/2027
**Team size:** 7 (roles follow the class poll)
**Main research paper:** Dell'Oglio, Bondielli, Marcelloni & Passaro, *An Experimental Comparison of the Most Popular Approaches to Fake News Detection*, **Information Sciences 2026**, arXiv:2603.25501
**Deliverables:** working Flask web app · four evaluated models · 2026 paper replication + one significant improvement · 3 lesson demos · notebooks · tests · diagrams · English/Arabic guides

---

## 1. Executive summary

- **It uses real data.** All reported model numbers come from the **ISOT Fake News dataset** (`Fake.csv` + `True.csv`), cleaned from 44,898 raw articles to **38,586 real labelled articles** (17,392 fake, 21,194 real). The only synthetic data is the explicit `python app.py --demo` smoke test, which is never used for reported results.
- **It fits NLP2 and the double-bonus conditions.** We bring a **2026 research paper**, implement and replicate its ISOT pipeline (`TF-IDF → linear classifier`), improve **one structural thing** in that pipeline, and measure a large, statistically significant performance gain.
- **The one improvement:** the paper's default TF-IDF lower-cases text and uses words. We **keep capital letters and use cased character n-gram TF-IDF** (`char_wb`, 3–5 characters, `lowercase=False`, `min_df=3`, 200k features, sublinear TF) with the **same linear SVM family**.
- **Result on the paper's own 60/20/20 test split (7,718 articles, seed 42):**

  | Model | Test accuracy | Test F1 | Test errors |
  |---|---:|---:|---:|
  | Paper-style TF-IDF + SVM | 0.9842 | 0.9824 | 122 |
  | **Ours: cased character TF-IDF + SVM** | **0.9983** | **0.9981** | **13** |

  F1 gain **+0.0157**, 95 % bootstrap CI **[+0.0127, +0.0189]**, McNemar exact **p ≈ 9.2 × 10⁻²⁹**,
  5-seed mean F1 **0.9985 ± 0.0006** vs **0.9817 ± 0.0018**.
- **The web app serves four models:** TF-IDF + Logistic Regression, LSTM, SBERT + SVM, and the improved cased character TF-IDF + SVM (primary by validation macro-F1). On the app's chronological 70/15/15 test split (5,733 articles) the improved model gets **accuracy 0.9984, macro-F1 0.9961, 9 errors**.
- **Every available NLP2 lesson is represented:** classification, IR, ranked IR, recommender systems, chatbots, and encoder–decoder are covered in the project and/or three small standalone files in `lesson_demos/` (each about 150–225 lines including comments and blank lines, heavily commented).
- **Honest limit:** ISOT is an easy in-domain dataset with strong style/source artifacts. These scores show **stylistic signal on ISOT**, not general fact-checking.

---

## 2. Team roles (7 people, following the poll)

| Poll role | Votes | Person(s) | Main files | Main deliverable |
|---|---:|---|---|---|
| Preprocessing | 1 | Person 1 | `src/preprocessing.py`, `src/data.py`, `notebooks/01_text_preprocessing.ipynb` | Cleaned dataset + chronological title-grouped splits + leakage audit |
| Embedding | 1 | Person 2 | `notebooks/02_embeddings.ipynb`, `src/encoding.py`, `src/sbert_svm.py` | Word2Vec/GloVe/SBERT comparison, TF-IDF encoder, calibrated SBERT + SVM |
| RNN MODEL | 2 | Persons 3 & 4 | `notebooks/03_rnn_models.ipynb`, `src/birnn.py` | Simple RNN + Stacked RNN metrics; BiRNN retained but not served |
| LSTM MODEL | 2 | Persons 5 & 6 | `src/train.py`, `notebooks/04_lstm_model.ipynb`; Person 6 also `research_paper/`, `src/improved_svm.py` | Trained calibrated LSTM (Person 5); **2026 paper replication + improvement + significance (Person 6)** |
| Deployment | 1 | Person 7 | `app.py`, `index.html`, `src/recommender.py`, `src/chatbot.py`, `tests/` | Working Flask app, API, UI, similar-news recommender, built-in chat assistant in the main page, passing tests (83) |
| **Total** | **7** | **7** | | |

> The poll gave two votes each to RNN MODEL and LSTM MODEL. The paper/improvement work is handled by **Person 6 inside the LSTM/evaluation block**, so the 7-person role split stays exactly as voted. Full per-person checklists, commands and presentation lines are in `TEAM_TASKS.md` and `TEAM_TASKS.ar.md`.

**Suggested presentation order (10–12 minutes):** Person 1 → Person 2 → Persons 3–4 → Person 5 → Person 6 → Person 7.

---

## 3. Data: what is used and why it is real

### 3.1 Raw data to cleaned dataset

| Step | Count | Notes |
|---|---:|---|
| `Fake.csv` (label = 1) | 23,481 | Real articles from the ISOT Kaggle dataset |
| `True.csv` (label = 0) | 21,417 | Real articles from the ISOT Kaggle dataset |
| Raw total | 44,898 | English news articles with `title`, `text`, `subject`, `date` |
| **Cleaned dataset** | **38,586** | **17,392 fake + 21,194 real** |
| Files | `data/processed/{train,val,test}.csv` | `content_clean` (case kept), `text_proc` (lower-cased lemmas), `label` |

Raw data lives in `data/raw/Fake.csv` and `data/raw/True.csv`; processed splits live in `data/processed/`.

### 3.2 Leakage-aware cleaning (why raw ISOT is "too easy")

In raw ISOT, many fake articles are re-posted from known fake-news sites and many real articles come from Reuters. Simple artifacts — "(Reuters)" at the start of a line, a fixed source tag, boilerplate — can give ≥ 99 % accuracy without learning anything about fake news. Our `clean_light` step:

- removes HTML tags, URLs, `@handles`;
- removes Reuters datelines and other source boilerplate;
- applies quality filters (at least 20 words, deduplication, conflicting-label removal, invalid dates);
- **keeps case and punctuation** for the modeling text (`content_clean`); `preprocess_heavy` (lower-case, stop-words, lemmas) is used only by the classical word-level models.

### 3.3 Two evaluation protocols (kept separate on purpose)

| Protocol | Used for | Split | Train / Val / Test | Test fake ratio |
|---|---|---|---:|---:|
| **Chronological, title-grouped** | Main app pipeline, LSTM, SBERT+SVM, improved serving model | 70 / 15 / 15, date-ordered, normalized-title groups kept together, seed 42 | 27,051 / 5,802 / **5,733** | 11.3 % (648 / 5,733) |
| **Paper protocol** | Replicating Dell'Oglio et al. (2026) and comparing our improvement | Stratified 60 / 20 / 20, seed 42 | 23,151 / 7,717 / **7,718** | ≈ 45.1 % (stratified to full data) |

- The **chronological split** models realistic serving: train on the past, test on later unseen articles, with grouped duplicate titles so near-duplicates cannot leak across splits.
- The **paper split** is stratified random 60/20/20 exactly as in the paper, so our paper-style baseline and our improvement are compared on the same rows and labels.
- Model selection, thresholds and calibration use **validation only**; the test split is evaluated once.
- Because the main chronological test set has only 11.3 % fake articles, **accuracy alone is misleading**; we report **macro-F1, fake-class F1, MCC and confusion matrices** as well.

---

## 4. NLP2 course alignment

The available platform lectures are in `D:\AI\fourth year\first term\NLP2\lectures\محاضرات المنصة` (Lectures 1–2, 4, 5–6, 7, 8) plus Lecture 3 (recommender systems) in `lectures\NLP Lecture 3.pdf`. See `NLP2_COURSE_MAP.md` for the short answer and full bonus checklist.

| Syllabus chapter / lecture | Key lecture ideas | Where it is demonstrated in this project | Coverage |
|---|---|---|---|
| **Ch. 1 Text Classification** (Lectures 1–2) | Naive Bayes, Logistic Regression, train/val/test, precision/recall/F1, overfitting | `simple_paper_demo.py`; `research_paper/paper_replication.py` (LR, SVM, NB); LSTM training/eval; notebook 05 | **Core** |
| **Ch. 2 Recommender Systems** (Lecture 3) | Content-based recommendation, user–user / item–item collaborative filtering | App `src/recommender.py` + `/api/recommendations` (content-based TF-IDF + SBERT cosine); `lesson_demos/01_ir_and_recommender.py` Part C (real news) and Part D (toy user–user CF) | **Core content-based + simple CF demo** |
| **Ch. 3 Information Retrieval** (Lecture 4) | Term–document incidence, inverted index, Boolean AND | `lesson_demos/01_ir_and_recommender.py` Part A — builds a real inverted index over 2,000 cleaned ISOT articles, answers `trump AND president` | **Simple demo** |
| **Ch. 4 Ranked IR** (Lectures 5–6) | TF-IDF weighting, Vector Space Model, cosine similarity ranking | `lesson_demos/01_ir_and_recommender.py` Part B; TF-IDF in baseline/improved models; cosine ranking in recommender | **Core + simple demo** |
| **Ch. 5 Machine Translation** (Lecture 8) | Encoder–decoder (seq2seq), context vector, bottleneck, attention idea | `lesson_demos/03_encoder_decoder.py` — toy GRU encoder–decoder that learns to reverse 3-digit sequences (100 train / 25 test, 23/25 = 92 % exact match) | **Architecture demo** (not a full MT system) |
| **Ch. 6 Chatbots & Dialogue Systems** (Lecture 7) | Rule-based ELIZA, retrieval-based bots, frame/slot (GUS) task agents | App `src/chatbot.py` + `POST /api/chat` + always-visible chat panel in the main field of `index.html` (round shortcut button bottom-right): ELIZA-style rules, TF-IDF cosine FAQ retrieval, session frame storing topic/turns, latest-analysis context, English + Arabic, no LLM; `lesson_demos/02_chatbot.py` (standalone 9-FAQ version) | **Core in-app assistant + standalone demo** |
| Ch. 7–9 (ASR, neural LM, end-to-end) | Not present in the available lecture PDFs | Not covered | Ask instructor if required |

### Which lecture topics were added to the app?

The app includes the **recommender** (`src/recommender.py`, similar news) and a **chatbot assistant** (`src/chatbot.py`, chat panel at the top of the main field, plus a round shortcut button at the bottom-right). Both stay simple and offline: the chatbot uses rules + TF-IDF retrieval + a tiny session frame, no LLM. The encoder–decoder stays a standalone teaching demo, and the three small files in `lesson_demos/` still run independently and do not touch the web app or reported results:

| File | What it covers | Sample result |
|---|---|---|
| `lesson_demos/01_ir_and_recommender.py` | Lecture 4 inverted index + Boolean AND; Lectures 5–6 TF-IDF cosine ranking; Lecture 3 content-based recommender on real cleaned ISOT + toy collaborative filtering | 2,000 real articles, 27,362 unique words; `trump` → 1,198 docs, `president` → 1,119 docs, `trump AND president` → 839 docs; content recommendation for a Turkey article returns a similar Turkey article (cosine 0.346); toy CF predicts Sport 4.00 for Alice; explains why ISOT has no users/ratings for CF |
| `lesson_demos/02_chatbot.py` | Lecture 7: ELIZA-style rules, retrieval-based FAQ (TF-IDF cosine), GUS-style frame/slot helper; also supports `--interactive` | 9 FAQ question–answer pairs; e.g. "what is the 2026 paper" matches cosine 1.00; slot frame topic=`paper`, detail=`results` produces the saved result; rule-based replies handle greetings/personal statements |
| `lesson_demos/03_encoder_decoder.py` | Lecture 8: GRU encoder reads 3 digits → final hidden state (context vector) → GRU decoder generates reversed sequence one token at a time | 125 sequences (100 train / 25 test), 150 epochs, ~18–20 s on CPU; **23/25 = 92 % exact match**; demonstrates teacher forcing, autoregressive decoding, and the context-vector bottleneck |

Why not collaborative filtering in the app? ISOT contains **articles and labels only** — no users, no ratings, no interaction history. Part D of Demo 1 shows collaborative filtering on a tiny toy ratings table and explicitly explains why it cannot be trained on ISOT. The separate MovieLens project in `lectures\تاسك\recsys_nn` is a different assignment/dataset and was deliberately not merged into this fake-news project.

---

## 5. System architecture and serving models

![System architecture](docs/architecture.png)

*Diagram source: `docs/make_architecture.py` → `docs/architecture.png`.*

### 5.1 Models in the web app (chronological 70/15/15 test set, 5,733 articles)

| Model | Test accuracy | Macro-F1 | Fake-class F1 | MCC | Decision threshold |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9918 | 0.9795 | 0.9637 | 0.9590 | 0.65 |
| LSTM (`Embedding(64) → Dropout → LSTM(48) → Dense(24) → sigmoid`, 790,897 params) | 0.9838 | 0.9596 | 0.9284 | 0.9193 | 0.80 |
| SBERT (`all-MiniLM-L6-v2`) + SVM | 0.9707 | 0.9269 | 0.8704 | 0.8539 | validation-chosen |
| **Char TF-IDF (cased) + SVM (ours, primary)** | **0.9984** | **0.9961** | **0.9930** | **0.9922** | **0.47** |

- Improved model validation results: accuracy 0.9984, macro-F1 0.9964; selected on validation: `C=4.0`, `class_weight="balanced"`, threshold 0.47.
- Improved model test confusion matrix `[[5083, 2], [7, 641]]` → **9 errors out of 5,733** (2 real flagged fake, 7 fake missed).
- LSTM is trained from scratch with frozen Word2Vec embeddings, class weights, early stopping, `ReduceLROnPlateau`; temperature scaling and threshold are fitted on validation only.
- The app selects its primary model by validation macro-F1 and exposes calibrated probabilities, per-model thresholds and a disagreement warning.

### 5.2 Web application

| Part | Details |
|---|---|
| Backend | `app.py` — Flask app + one-command pipeline (`python app.py`); loads `src/chatbot.py` for `/api/chat` |
| Frontend | `index.html` — single self-contained page (no JS build step), including the always-visible chat panel in the main field + round shortcut button |
| Endpoints | `GET /api/health`, `GET /api/metrics`, `GET /api/sample`, `POST /api/predict`, `POST /api/recommendations`, `POST /api/chat` |
| Input | Title + article text (or "Load random test article"); chat message (max 500 characters, English or Arabic) |
| Output | Verdict stamp, per-model calibrated probabilities and agreement warning, top words (linear models) / character n-grams (improved model), similar dataset articles, test metrics table, chatbot answers |
| Chatbot | `src/chatbot.py`: rule-based small talk, TF-IDF cosine FAQ retrieval (328 English + 123 Arabic examples), validated session frame (`topic`, `turns`) for follow-ups, optional latest `/api/predict` context ("Explain my last analysis"), friendly fallback with clickable suggestions. Chat panel sits at the top of the main field (always open; a round shortcut button sits bottom-right; `#chat` scrolls to it); nothing is stored on the server |
| Recommender | Content-based retrieval: word-bigram TF-IDF + SBERT cosine when the verified embedding cache exists; shows similarity ≠ probability and dataset labels ≠ fact-check |
| Storage | `models/baseline.pkl`, `models/lstm_model.keras`, `models/vocab.json`, `models/sbert_svm.joblib`, `models/improved_svm.joblib`, `models/metrics.json` |
| Tests | `python -m pytest tests -q` → **83 passed** (19 core + 64 chatbot) |
| URL | `http://127.0.0.1:5057` (change with `--port`); restart an older running server to load the chat route |

**Why the app shows warnings:** a 0.9984 in-domain score can look overconfident. The app reports calibrated probabilities, per-model disagreement, and the sentence "style signal, not a fact-check". This is also the idea behind the optional R2VC 2026 reading (retrieve → verify → calibrate confidence → abstain).

**How the chatbot connects to the lecture and the page:** it follows Lecture 7 in four small steps — (1) reply rules for greetings/thanks/goodbye, (2) TF-IDF cosine retrieval against project FAQ examples, (3) a frame/slot session object (`{"topic": ..., "turns": ...}`) returned to the browser and sent back on the next message so "tell me more" / "why?" (and Arabic "المزيد" / "لماذا؟") continue the current topic, and (4) the browser's latest `/api/predict` result passed as `context`, so the bot can explain the verdict, per-model scores and disagreement. Unknown or off-topic messages (e.g. "tell me a joke") return a fallback with suggested questions instead of pretending to know. Unit tests cover every layer and the HTTP validation (`tests/test_chatbot.py`).

---

## 6. The 2026 paper and our improvement

### 6.1 What the paper does

**Dell'Oglio, Bondielli, Marcelloni & Passaro (2026),** *An Experimental Comparison of the Most Popular Approaches to Fake News Detection*, *Information Sciences* 2026, doi:10.1016/j.ins.2026.123407, arXiv:2603.25501 (26 March 2026).

- Compares **12 fake-news detection approaches** on **10 datasets** under one protocol:
  traditional ML on TF-IDF (LR, SVM, NB), deep learning from scratch (CNN, BiLSTM with Word2Vec, CNN-BERT), and fine-tuned Transformers (BERT, DeBERTa, etc.).
- Datasets without official splits use **stratified 60/20/20** train/validation/test; main metric **F1**.
- ISOT hyper-parameters used here (paper Appendix B): LR — no penalty, lbfgs; SVM — L1, C=1, squared hinge, dual=False; NB — alpha=0.01.
- For ISOT (raw data, paper Table 5): LR .99, SVM .99, NB .96, CNN .96, BiLSTM .97, CNN-BERT .99, BERT 1.0, DeBERTa 1.0 F1.
- **Key warning:** ISOT is "relatively simple" and has strong dataset-specific artifacts; cross-dataset median F1 drops to about **0.50–0.53**. High in-domain ISOT scores do not prove fake-news detection in general.

The PDF is stored at `research_paper/paper/delloglio_2026_fake_news_comparison.pdf`; more detail is in `PAPER_SIMPLE_GUIDE.md`, `PAPER_SIMPLE_GUIDE.ar.md`, `research_paper/paper/PAPER_2026_SUMMARY.md` and `PAPER_STRUCTURE.md`.

### 6.2 What we replicated

`research_paper/paper_replication.py` loads our **leakage-cleaned ISOT** (38,586 rows), makes the paper's **stratified 60/20/20 split** (seed 42: 23,151 / 7,717 / 7,718), and trains the paper's three traditional baselines with the paper's ISOT settings:

| Model (seed 42, cleaned ISOT, test = 7,718) | Accuracy | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Paper LR (lower-cased word TF-IDF) | 0.9841 | 0.9844 | 0.9802 | 0.9823 | 0.9678 |
| Paper SVM (lower-cased word TF-IDF) | 0.9842 | 0.9850 | 0.9799 | 0.9824 | 0.9681 |
| Paper NB (lower-cased word TF-IDF) | 0.9328 | 0.9193 | 0.9327 | 0.9260 | 0.8644 |

We did **not** reproduce the paper's neural models (CNN, BiLSTM, BERT, DeBERTa) or its other nine datasets. Our project has its own LSTM (different split/protocol), and notebook 05 contains an optional unexecuted Transformer cell. This scope is stated openly.

### 6.3 The one structural change

![Paper and improvement architecture](docs/paper_improvement.png)

The paper's TF-IDF view is lower-cased word unigrams — it removes capital letters even though the paper itself notes capitalization can be a fake-news signal.

**Our single change:** keep the exact `TF-IDF → linear classifier` pipeline from the Text Classification lesson, but replace the TF-IDF view with **cased character n-gram TF-IDF**:

```python
TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                min_df=3, max_features=200_000, sublinear_tf=True)
```

with **Linear SVM** (`LinearSVC(class_weight="balanced")`; `C` chosen on validation only). Character n-grams with case preserved capture punctuation, capitals, suffixes, typos and formatting (for example "US" vs "us", "Trump" vs "trump", exclamation patterns). It is a **single structural change** to the paper's feature view, not a bag of unrelated tricks.

The same idea is 10 lines of feature configuration in `simple_paper_demo.py` (beginner demo) and in `src/improved_svm.py` (production model, plus Platt calibration for probabilities).

### 6.4 Ablation and results (paper protocol, seed 42)

| Model | Validation F1 | Test accuracy | Test F1 | Test errors* |
|---|---:|---:|---:|---:|
| Paper SVM (lower-cased word TF-IDF) | — | 0.9842 | 0.9824 | 122 |
| Paper LR (lower-cased word TF-IDF) | — | 0.9841 | 0.9823 | 123 |
| Paper NB (lower-cased word TF-IDF) | — | 0.9328 | 0.9260 | 519 |
| Ours SVM — cased word 1–2 grams, sublinear TF | 0.9934 | 0.9940 | 0.9934 | 46 |
| Ours LR — cased word 1–2 grams | 0.9892 | 0.9907 | 0.9896 | 72 |
| Ours SVM — cased word + 10 style features | 0.9965 | 0.9968 | 0.9964 | 25 |
| Ours LR — cased word + 10 style features | 0.9942 | 0.9948 | 0.9942 | 40 |
| Ours LR — cased character TF-IDF | 0.9976 | 0.9981 | 0.9978 | 15 |
| **Ours SVM — cased character TF-IDF (final)** | **0.9983** | **0.9983** | **0.9981** | **13** |
| Ours SVM — word + style + char (char weight 0.4) | 0.9976 | 0.9973 | 0.9970 | 21 |
| Ours SVM — word + style + char (char weight 0.7) | 0.9978 | 0.9979 | 0.9977 | 16 |

\* Errors computed from rounded accuracy: `round((1 − accuracy) × 7,718)`; exact error counts for the main comparison are in `significance.json` (122 → 13). All values are in `research_paper/results/replication_results.csv`.

**Why cased character TF-IDF is the selected model:** it has the best **validation macro-F1 (0.9983)** among the single-change candidates and is the simplest single modification of the paper's pipeline. Its test score is reported once, not used for selection.

### 6.5 Statistical comparison (Paper SVM vs our final model, seed 42)

| Test | Result |
|---|---|
| F1 baseline → improved | 0.9824 → **0.9981** (gain **+0.01571**) |
| Paired bootstrap 95 % CI for F1 gain | **[+0.01272, +0.01885]** |
| McNemar exact test | only-baseline-correct = 4, only-improved-correct = 113, **p = 9.245 × 10⁻²⁹** |
| Test errors | 122 → **13** (out of 7,718) |

### 6.6 Stability across five split seeds (42–46)

![Five-seed mean F1 comparison](research_paper/results/f1_comparison.png)

| Model | Mean test accuracy ± std | Mean test F1 ± std | Mean MCC ± std |
|---|---:|---:|---:|
| Paper SVM (word TF-IDF) | 0.9835 ± 0.0016 | 0.9817 ± 0.0018 | 0.9668 ± 0.0033 |
| Ours SVM (cased word) | 0.9940 ± 0.0007 | 0.9934 ± 0.0008 | 0.9880 ± 0.0015 |
| Ours SVM (cased word + style) | 0.9963 ± 0.0008 | 0.9959 ± 0.0009 | 0.9926 ± 0.0015 |
| **Ours SVM (cased char) — final** | **0.9986 ± 0.0005** | **0.9985 ± 0.0006** | **0.9972 ± 0.0010** |

Per-seed test errors of the final model: 13, 16, 6, 8, 10. Source: `research_paper/results/seed_runs.csv`, `seed_summary.csv`; the executed notebook is `research_paper/notebooks/05_research_paper_2026.ipynb`.

### 6.7 Beginner-friendly one-file version

`python simple_paper_demo.py` (~2 minutes) runs the same split and idea with default `LinearSVC(C=1)` for both models:

| Model | Features | Train time | Validation F1 | Test accuracy | Test F1 | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: lower-cased word TF-IDF + LinearSVC | 84,530 | 9 s | 0.9839 | 0.9856 | 0.9840 | 111 |
| Improved: cased char TF-IDF + LinearSVC | 200,000 | 119 s | 0.9987 | 0.9986 | 0.9984 | **11** |

F1 gain +0.0144, **100 fewer errors**. (Numbers differ slightly from the tuned replication above because both demo models use `C=1`.)

---

## 7. Limitations and responsible interpretation

1. **ISOT is not a fact-checking benchmark.** Real articles mostly come from Reuters; fake ones come from flagged sites. Topic, formatting and source style differ strongly between classes. Our scores measure this **in-domain stylistic signal**.
2. **No cross-dataset test was run.** The 2026 paper itself shows models trained on one dataset fall to about 0.50 F1 on another. We make no claim about unseen publishers or datasets.
3. **Not directly comparable to the paper's reported ISOT numbers.** The paper evaluates raw ISOT; we remove Reuters datelines and boilerplate first. The fair comparison is paper-style pipeline vs our change **on our same split**.
4. **Scope of replication.** We replicated the paper's protocol and three traditional-ML ISOT models, not its CNN/BiLSTM/BERT/DeBERTa experiments or its other nine datasets.
5. **Labels are dataset labels**, not manual per-article fact-checks. The web app clearly labels the verdict as a style signal, shows calibrated probabilities and disagreement warnings, and marks similarity scores as not probabilities.
6. **Recommender is content-based only.** ISOT has no user ratings or interaction history, so collaborative filtering cannot be trained; the toy example in `lesson_demos/01_ir_and_recommender.py` explains the idea without pretending it is used in the app.
7. **The chatbot and encoder–decoder are course components, not big AI systems.** The in-app chatbot is an offline rule/retrieval/session-frame assistant with a fixed FAQ — not an LLM. The encoder–decoder demo is a toy digit-reversal seq2seq model illustrating the lecture architecture, not a machine-translation system.

---

## 8. How to run everything

From `D:\AI\fourth year\first term\Projects\New folder\nlp` (Python 3.10–3.12):

```bash
# 1) Main web app + full pipeline (http://127.0.0.1:5057)
python app.py
python app.py --demo              # 1-minute synthetic smoke test (NEVER for reported results)
python app.py --retrain --epochs 15 --no-serve

# 2) Beginner paper experiment (baseline vs our single change, ~2 min)
python simple_paper_demo.py

# 3) Three simple NLP2 lesson demos
python lesson_demos/01_ir_and_recommender.py
python lesson_demos/02_chatbot.py
python lesson_demos/02_chatbot.py --interactive
python lesson_demos/03_encoder_decoder.py

# 4) Full 2026-paper protocol + statistics (already saved)
python research_paper/paper_replication.py
python research_paper/paper_replication.py --seeds 43 44 45 46

# 5) Serving version of the improved model (chronological 70/15/15)
python -m src.improved_svm

# 5b) Chatbot from the terminal (the web app has the same bot in the chat panel at the top of the main field)
python -m src.chatbot "How accurate is the model?"
python -m src.chatbot              # interactive, remembers the topic

# 6) Tests
python -m pytest tests -q         # 83 passed

# 7) Regenerate architecture diagrams
python docs/make_architecture.py
```

Notebooks: `notebooks/01–04` (team experiments) and `research_paper/notebooks/05_research_paper_2026.ipynb` (already executed with final results; set `RERUN=True` in cell 1 to recompute).

---

## 9. Bonus checklist (from the instructor's screenshot)

| Screenshot condition | Our evidence | Status |
|---|---|---|
| Bring a **research paper** about the idea | Dell'Oglio et al., *Information Sciences* **2026**, arXiv:2603.25501 — same ISOT dataset and TF-IDF/linear-classifier pipeline; PDF + summary + guide included | ✅ |
| Implementation must match the paper; instructor asks about paper + code | `simple_paper_demo.py` (readable one-file replication of the idea) + `research_paper/paper_replication.py` (paper protocol 60/20/20, F1, LR/SVM/NB hyper-parameters) + executed notebook 05 | ✅ (traditional-ML ISOT part; scope stated openly) |
| Improve the paper's pipeline and improve performance → bonus | One structural change: lower-cased word TF-IDF → **cased character n-gram TF-IDF** with same linear SVM family. Test F1 **0.9824 → 0.9981**, errors **122 → 13**, McNemar p = 9.2 × 10⁻²⁹, bootstrap CI strictly positive, 5-seed mean **0.9817 → 0.9985** | ✅ |
| Paper is dated **2026** → **double bonus** | *Information Sciences* 2026, arXiv 26 Mar 2026 | ✅ |

**What to open live when asked "show me paper + code":**

1. `research_paper/paper/` PDF — Section 3 (experimental setup) and Table 5 (ISOT results).
2. `simple_paper_demo.py` — the one structural feature change.
3. `research_paper/results/replication_results.csv`, `significance.json`, `seed_summary.csv`.
4. `src/improved_svm.py` + live app (4th model, character n-gram explanations, similar news).
5. `docs/paper_improvement.png` — the single-change diagram.

**One-sentence defense:**
*"We took a 2026 benchmark paper on ISOT, replicated its TF-IDF linear baselines on the same fair 60/20/20 split, and changed one thing — keep capitalization and use cased character n-grams — which raised test F1 from 0.9824 to 0.9981 and cut errors from 122 to 13, stable across five seeds; the web app serves that model alongside the LSTM and SBERT+SVM, ships a small offline rule/retrieval chat assistant, and three short demos connect the remaining NLP2 lessons."*

---

## 10. Likely instructor questions (short answers)

| Question | Answer |
|---|---|
| Is this real data? | Yes — ISOT `Fake.csv` + `True.csv`, 44,898 raw articles → 38,586 after cleaning. Only `--demo` uses synthetic data, and it is never reported. |
| What is the paper and is it 2026? | Dell'Oglio et al., *An Experimental Comparison of the Most Popular Approaches to Fake News Detection*, *Information Sciences* 2026, arXiv:2603.25501 (26 Mar 2026). |
| What did you take from the paper? | The ISOT 60/20/20 protocol, F1 metric, TF-IDF baseline settings (LR/SVM/NB), and the fair comparison design. |
| What is your improvement? | One structural change: lower-cased word TF-IDF → cased character n-gram TF-IDF (`char_wb`, 3–5, `lowercase=False`, `min_df=3`, 200k features, sublinear TF), same linear SVM family. |
| Did you beat the paper's .99? | Not a fair comparison — the paper reports raw ISOT, ours is leakage-cleaned. Our fair comparison is paper-style SVM vs ours on the same split: F1 .9824 → .9981, 122 → 13 errors. |
| Why character n-grams? | Character n-grams capture prefixes/suffixes, punctuation, capitals, typos and formatting; the paper itself notes capitalization is a fake-news signal, yet default TF-IDF lowercases text. |
| Is the gain real or noise? | McNemar exact p ≈ 9.2 × 10⁻²⁹, paired bootstrap 95 % CI [+0.0127, +0.0189], and 5-seed mean F1 0.9985 ± 0.0006 vs 0.9817 ± 0.0018. |
| Does this detect fake news in general? | No. ISOT scores are in-domain style/artifact signals; the paper shows cross-dataset F1 drops to ~0.50. We ran no cross-dataset test and say so in the app and report. |
| Where is the recommender lesson? | Content-based similar-news retrieval in the app (`src/recommender.py`), plus `lesson_demos/01_ir_and_recommender.py` with real-article recommendations and a toy collaborative-filtering example. |
| Where is the chatbot lesson? | In the app: chat panel at the top of the main field (a round shortcut button sits bottom-right; `#chat` focuses it) → `src/chatbot.py` + `POST /api/chat` (rules, TF-IDF cosine retrieval over 328 EN + 123 AR FAQ examples, session frame for "tell me more"/"why?", latest-analysis context; no LLM). `lesson_demos/02_chatbot.py` is the small standalone lecture version. |
| Does the chatbot use an LLM or the internet? | No. It is rules + TF-IDF cosine FAQ retrieval + a tiny session frame; it runs locally with the Flask app and stores nothing on the server. |
| Where is the encoder–decoder lesson? | `lesson_demos/03_encoder_decoder.py`: toy GRU encoder–decoder reversing 3-digit sequences, 92 % exact test match; shows context-vector bottleneck. |
| Why is there no collaborative filtering in the app? | ISOT has no users, ratings, or interaction history; only content features exist. |
| What does the app show for one article? | Verdict, four models' calibrated probabilities and thresholds, disagreement warning, top words / character n-grams, similar dataset articles, and test metrics. |

---

## 11. File map

| Path | Role |
|---|---|
| `app.py`, `index.html` | Flask API + single-page UI (including the always-visible chat panel in the main field + round shortcut button), one-command pipeline |
| `simple_paper_demo.py` | Beginner one-file replication of the paper idea (baseline vs our change) |
| `src/preprocessing.py`, `src/data.py` | Cleaning, leakage removal, chronological title-grouped splits |
| `src/encoding.py`, `src/train.py` | TF-IDF/LSTM encoding, baseline + LSTM training/eval/plots |
| `src/sbert_svm.py`, `src/improved_svm.py` | SBERT + SVM; **our improved cased char TF-IDF + SVM** |
| `src/recommender.py` | Content-based similar-news retrieval (TF-IDF + SBERT cosine) |
| `src/chatbot.py` | Offline project chatbot: rules + FAQ retrieval + session frame + latest-analysis context (EN/AR) |
| `lesson_demos/01–03` | IR + recommender, chatbot, encoder–decoder demos |
| `research_paper/` | 2026 paper PDF/summary, replication script, executed notebook 05, results |
| `docs/architecture.png`, `docs/paper_improvement.png` | Architecture diagrams (generated by `docs/make_architecture.py`) |
| `models/` | `baseline.pkl`, `lstm_model.keras`, `vocab.json`, `sbert_svm.joblib`, `improved_svm.joblib`, metrics JSONs |
| `results/` | `final_results.csv`, plots, embedding results |
| `notebooks/01–04` | Team experiment notebooks (preprocessing, embeddings, RNN, LSTM) |
| `tests/` | 83 unit/API tests (`test_core.py` 19 + `test_chatbot.py` 64; `python -m pytest tests -q`) |
| `PAPER_SIMPLE_GUIDE.md` / `.ar.md` | Beginner guide to paper, improvement and future ideas (English/Arabic) |
| `TEAM_TASKS.md` / `.ar.md` | 7-person task plan and run commands (English/Arabic) |
| `NLP2_COURSE_MAP.md` | Short course-fit answer, lesson map, bonus checklist |
| `REPORT.md` / `REPORT.ar.md` | This final report in English / Arabic |
| `Fake_News_Detection_NLP2_Presentation.pptx` / `.pdf` | 17-slide final presentation (16:9, speaker notes included) + PDF preview |
| `docs/make_presentation.py`, `docs/ppt_kit.py` | Generator for the presentation and its 5-seed chart (`docs/presentation_ablation.png`) |
| `README.md` | Entry point and commands |
