# Is this a good project for NLP2? — Course Map, Real-Data Check, and Bonus Checklist

> Full details, result tables, architecture diagrams and viva Q&A: **`REPORT.md`** (English) / **`REPORT.ar.md`** (Arabic).

## Short answer

**Yes — it is a strong NLP2 project, if you present it honestly.**

- Its **core** is Text Classification + Information Retrieval + content-based recommendation + a **2026 research paper** that we replicate and improve.
- That directly matches the **bonus conditions** in the instructor's screenshot (2026 paper + implementation matching + pipeline improvement with better measured performance).
- The available NLP2 lectures also include **collaborative filtering**, **chatbots**, and **encoder-decoder (seq2seq)**. The app includes the content-based recommender and an offline **chat assistant in the main field** (`src/chatbot.py` + always-visible chat panel + round shortcut button, rules + TF-IDF FAQ retrieval + session frame), while three tiny standalone demos in `lesson_demos/` cover IR, a 9-FAQ chatbot and encoder–decoder so every available lecture has runnable code you can explain.
- We did **not** build a full machine-translation system or a generative LLM chatbot. Be clear about that boundary: the in-app chatbot is a small offline rule/retrieval/session bot (no LLM, no API key), and the encoder–decoder is a toy demo.

---

## 1. Is it on real data?

**Yes.** Everything reported for the fake-news model uses the **ISOT** dataset — real English news articles from Kaggle (`Fake.csv` + `True.csv`), not generated examples.

| Item | Value |
|---|---:|
| Raw articles in `Fake.csv` + `True.csv` | 44,898 (23,481 fake + 21,417 real) |
| After cleaning/filters (used everywhere) | **38,586** (17,392 fake = 1, 21,194 real = 0) |
| Paper-protocol test set (60/20/20, seed 42) | 7,718 articles |
| App chronological test set (70/15/15) | 5,733 articles |

- **Where the real data lives:** `data/raw/Fake.csv`, `data/raw/True.csv`; processed copies in `data/processed/{train,val,test}.csv`.
- **Labels:** the dataset's own `fake`/`real` labels, cleaned to `1 = fake`, `0 = real`. They are dataset labels; we did not manually fact-check each article.
- **The only synthetic data** is `python app.py --demo` (a 1-minute smoke test, kept in `demo_run/`, shown with a demo banner). None of the reported numbers use it.
- **Lesson demos:** Demo 1 uses 2,000 real cleaned articles; Demo 2 uses a real project FAQ (a few answer sentences written for the demo); Demo 3 uses a **toy digit-reversal task** explicitly to explain the encoder-decoder structure (not real translation data).
- **Recommendations in the app** search the real cleaned ISOT articles. The collaborative-filtering part of Demo 1 uses a tiny hand-made ratings table **only to explain the lecture**, because ISOT has no users or ratings.

---

## 2. NLP2 lesson coverage map

Available platform lectures: `D:\AI\fourth year\first term\NLP2\lectures\محاضرات المنصة` (Lectures 1–2, 4, 5–6, 7, 8) + the recommender lecture 3 in `lectures\NLP Lecture 3.pdf`.

| Syllabus chapter | What the lecture covers | Where it is in this project | Status |
|---|---|---|---|
| **Ch. 1 Text Classification** (Lectures 1–2) | Naive Bayes, Logistic Regression, train/val/test, precision/recall/F1, overfitting | `simple_paper_demo.py`, `research_paper/paper_replication.py` (NB/LR/SVM), `src/train.py` (LSTM), `notebooks/04_lstm_model.ipynb`, `src/improved_svm.py` | **Core** |
| **Ch. 2 Recommender Systems** (Lecture 3) | Content-based, user-user and item-item collaborative filtering | App: `src/recommender.py` + `/api/recommendations` (content-based TF-IDF + SBERT cosine). CF toy example: `lesson_demos/01_ir_and_recommender.py` Part D | **Core content-based + simple CF demo** |
| **Ch. 3 Information Retrieval** (Lecture 4) | Inverted index, Boolean AND query processing | `lesson_demos/01_ir_and_recommender.py` Part A (builds an index on 2,000 real articles) | **Simple demo** |
| **Ch. 4 Ranked IR** (Lectures 5–6) | TF-IDF weighting, Vector Space Model, cosine similarity | `lesson_demos/01_ir_and_recommender.py` Part B; also used in `src/recommender.py`, baseline TF-IDF, paper replication | **Core + simple demo** |
| **Ch. 5 Machine Translation** (Lecture 8) | Seq2Seq encoder–decoder, context-vector bottleneck, attention idea | `lesson_demos/03_encoder_decoder.py` — toy GRU encoder–decoder that reverses digit sequences on unseen examples; prints the same encoder→state→decoder diagram | **Architecture demo (not a full MT system)** |
| **Ch. 6 Chatbots & Dialogue Systems** (Lecture 7) | Rule-based ELIZA, retrieval-based (TF-IDF cosine), generation, frame/slot GUS architecture | App: `src/chatbot.py` + `POST /api/chat` + always-visible chat panel at the top of the main field in `index.html` (round shortcut button bottom-right): ELIZA-style rules, TF-IDF cosine retrieval over 328 EN + 123 AR FAQ examples, session frame with topic/turns, latest-analysis context; no LLM. Standalone: `lesson_demos/02_chatbot.py` (same three ideas on 9 FAQ pairs) | **Core in-app assistant + simple demo** |
| **Ch. 7 ASR / Ch. 8 Neural LM / Ch. 9 End-to-End** | Not in the available platform PDFs; no separate project requirement found | Not covered. Ask the instructor if any of these is required for the final project. | **Gap (ask first)** |

**What this means:** if the instructor only asks for a paper-based NLP project + web app, the core is enough. The app also has the content-based recommender and a small offline chat assistant (Lecture 7) in a panel at the top of the main field (a round shortcut button sits at the bottom-right); if the instructor wants to see **all lessons represented**, the three small standalone demos make that easy to show without complicating the fake-news pipeline.

---

## 3. How to run everything (beginner order)

```bash
# from D:\AI\fourth year\first term\Projects\New folder\nlp

# 1) The simplest paper experiment: baseline vs our improvement (~2 minutes)
python simple_paper_demo.py

# 2) Lesson demos (~1-30 seconds each)
python lesson_demos/01_ir_and_recommender.py       # IR, ranked IR, recommender + CF toy
python lesson_demos/02_chatbot.py                  # rule-based, retrieval, frame chatbot
python lesson_demos/03_encoder_decoder.py          # toy seq2seq encoder-decoder

# 3) Full results (already saved; rerun only if needed)
python research_paper/paper_replication.py         # seed 42 (~10 min)
python research_paper/paper_replication.py --seeds 43 44 45 46   # extra seeds

# 4) Full web application (http://127.0.0.1:5057) — chat panel sits at the top of the main field (#chat focuses it)
python app.py
python -m src.chatbot "How accurate is the model?"   # same chatbot from the terminal

# 5) Tests (83 tests: core + chatbot)
python -m pytest tests -q
```

---

## 4. Bonus checklist (from the instructor's screenshot)

The screenshot (Eng. Hajar Mahmoud) says:
1. Bring a **research paper** explaining the idea, and your implementation should go with the paper — the instructor will ask about **paper + code**.
2. If you **improve something in the paper's pipeline and improve performance** → bonus.
3. If the paper's date is **2026** → **double bonus**.

| Condition | Our evidence | Met? |
|---|---|---|
| Paper about the idea | Dell'Oglio, Bondielli, Marcelloni, Passaro, *An Experimental Comparison of the Most Popular Approaches to Fake News Detection*, **Information Sciences 2026**, arXiv:2603.25501 (26 Mar 2026) — same ISOT dataset and same TF-IDF/linear-classifier family as our core | ✅ |
| Implementation matches the paper | `research_paper/paper_replication.py` + `paper/` PDF: replicates paper's ISOT **60/20/20 stratified split**, F1, and LR/SVM/NB with the paper's ISOT hyper-parameters; `simple_paper_demo.py` is the readable version | ✅ (for the traditional TF-IDF baselines) |
| Improvement in the paper's pipeline | One structural change: lower-cased word TF-IDF → **cased character n-gram TF-IDF** (`char_wb`, 3–5), same Linear SVM family and protocol | ✅ |
| Improved performance | Same split (seed 42): F1 **0.9824 → 0.9981**, errors **122 → 13**; McNemar p ≈ **9.2 × 10⁻²⁹**; 95% CI **[+0.0127, +0.0189]**; 5-seed mean F1 **0.9817 → 0.9985** | ✅ |
| Paper date is 2026 | 2026 journal/preprint | ✅ → meets the stated **double-bonus** conditions |

**Be honest about scope (important if asked):**

- We replicated and improved the paper's **ISOT TF-IDF + LR/SVM/NB** experiment. We did **not** reproduce all 12 paper methods (CNN, BiLSTM, CNN-BERT, BERT, DeBERTa, LLMs) or all 10 datasets.
- We report our numbers on **cleaned ISOT**, so our numbers are **not directly comparable** to the paper's raw-ISOT table numbers. The fair comparison is paper-style baseline vs our improvement on **the same split**.
- Our improved model catches ISOT's writing style/source artefacts; it is **not** a general fact-checking tool. The paper itself shows models collapse to ~0.50 F1 on other datasets.

**What to open when the instructor says "show me paper + code":**

1. PDF: `research_paper/paper/delloglio_2026_fake_news_comparison.pdf` — Section 3 (experimental setup), Table 5 (ISOT results).
2. Code: `simple_paper_demo.py` (the one-line feature change) then `research_paper/paper_replication.py` (full protocol).
3. Results: `research_paper/results/replication_results.csv`, `significance.json`, `seed_summary.csv`.
4. App model: `src/improved_svm.py`, `models/improved_svm_metrics.json`, and the live Flask app.

---

## 5. Do you need to add more?

| Situation | Recommendation |
|---|---|
| Instructor grades a **research-paper implementation + working project** | You are ready. Do not add complexity; master `simple_paper_demo.py`, the paper summary, and the app demo. |
| Instructor expects **all NLP2 lessons** to appear | Show the three `lesson_demos/` files. They are short and explainable; each prints its lecture concept. |
| Instructor explicitly requires **chatbot/encoder-decoder inside the web app** | Chatbot: **already in the app** — use the chat panel at the top of the main field (or click the round shortcut button bottom-right / open `/#chat`), backend `src/chatbot.py` + `POST /api/chat`, no LLM. Encoder–decoder: explain the toy `lesson_demos/03_encoder_decoder.py`; a full translation system is out of scope for this project. |
| You have extra time and want a stronger scientific result | Best next step: test the improved model on a **second dataset** (cross-dataset), or error-analyze the 13 remaining mistakes. Avoid adding heavy BERT/LLM work just for show. |

**What not to do:** do not merge the MovieLens recommender project from `lectures\تاسك` into this fake-news app; do not describe the chat assistant as an LLM (it is rules + retrieval + session frame); and do not claim the encoder–decoder demo is a translation system. Keep each file's purpose obvious.

---

## 6. Suggested 8–10 minute presentation

| Minute | Who | What | File to show |
|---|---|---|---|
| 0:00–1:30 | Person 1 | Real data: ISOT 38,586 cleaned articles; label leakage removed; 70/15/15 chronological split | `data/processed`, `src/preprocessing.py` |
| 1:30–4:00 | Person 6 | The 2026 paper: 12 methods, 10 datasets, E1–E4, high in-domain vs ~0.50 cross-dataset; our replication protocol | `PAPER_SIMPLE_GUIDE.md`, PDF Section 3 & Table 5 |
| 4:00–5:30 | Person 6 | Our one change: cased character TF-IDF + SVM; results and significance | `simple_paper_demo.py`, `replication_results.csv`, `significance.json` |
| 5:30–7:30 | Person 7 | Live web app: verdict, 4 models, character n-gram explanation, similar news, in-page chat panel (EN/AR, explains the latest result) | `python app.py`, `src/chatbot.py` |
| 7:30–9:00 | Persons 2–4 | One-minute tour of lesson demos: IR/recommender, chatbot, encoder-decoder | `lesson_demos/01–03` |
| 9:00–10:00 | Everyone | Honest limits + future work (cross-dataset test) + Q&A | `seed_summary.csv` |

**One-sentence defense:** *"We took a 2026 benchmark paper on the ISOT dataset, replicated its TF-IDF linear baselines on the same fair split, and improved one thing — keeping case and using character n-grams — which raised F1 from 0.9817 to 0.9985 across five seeds; the web app runs the model and a small offline chat assistant, and three short demos connect the rest of the NLP2 lessons."*
