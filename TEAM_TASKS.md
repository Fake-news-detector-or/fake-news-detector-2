# Team tasks — Fake News Detector (7 people)

This is the final, full version of the project: preprocessing → embeddings → RNN → LSTM → evaluation →
paper replication/improvement → Flask web app. The task split follows the class poll exactly:

| Poll role | Votes | People in this plan |
|---|---:|---|
| Preprocessing | 1 | Person 1 |
| Embedding | 1 | Person 2 |
| RNN MODEL | 2 | Persons 3 and 4 |
| LSTM MODEL | 2 | Persons 5 and 6 |
| Deployment | 1 | Person 7 |
| **Total** | **7** | **7 people** |

> The paper/improvement is part of the **LSTM MODEL / evaluation** block (Person 6), because it uses the same
> TF-IDF → linear classifier pipeline as the Text Classification lesson and is compared with the LSTM results.

---

## Project at a glance

- **Dataset:** ISOT Fake News (Fake.csv + True.csv), cleaned to **38,586 articles**.
- **Labels:** `1 = fake`, `0 = real` (fake is the positive class).
- **Main split:** chronological, title-grouped **70 / 15 / 15** (train 27,051 · val 5,802 · test 5,733).
- **Research split:** stratified **60 / 20 / 20** (paper protocol, test 7,718).
- **Models:** TF-IDF + Logistic Regression baseline · LSTM · SBERT + SVM · **cased character TF-IDF + SVM (our paper improvement)**.
- **Web app:** Flask API + one self-contained `index.html` (verdict, per-model bars, explanations, similar news, metrics).
- **Tests:** `python -m pytest tests -q`.

### Files everyone should know

| Path | What it contains |
|---|---|
| `app.py` | one-command pipeline, Flask API, model loading/prediction |
| `index.html` | complete UI (HTML + CSS + JS in one file), including the always-visible chat panel in the main field + round bottom-right shortcut button |
| `src/preprocessing.py` | light cleaning (leakage removal) + heavy preprocessing |
| `src/data.py` | dataset download, quality filters, chronological title-grouped splits |
| `src/encoding.py` | word/char TF-IDF encoder + LSTM token encoding |
| `src/train.py` | LSTM + TF-IDF/LogReg baseline, metrics, plots |
| `src/sbert_svm.py` | Sentence-BERT embeddings + calibrated SVM |
| `src/improved_svm.py` | **our improvement:** cased char n-gram TF-IDF + calibrated Linear SVM |
| `src/recommender.py` | content-based similar-news retrieval (TF-IDF + SBERT) |
| `src/chatbot.py` | offline project chatbot: rules + FAQ retrieval (EN/AR) + session frame + latest-analysis context |
| `src/birnn.py` | retained BiRNN loader (not loaded by the web app) |
| `notebooks/01–04` | Preprocessing · Embeddings · RNN · LSTM |
| `research_paper/` | downloaded paper, paper summary/structure, replication script, results, notebook 05 |
| `docs/` | architecture diagrams (`architecture.png`, `paper_improvement.png`) and generator |
| `REPORT.md` / `REPORT.ar.md` | final full report (English / Arabic) |
| `NLP2_COURSE_MAP.md` | real-data answer, NLP2 lecture map, bonus checklist |
| `lesson_demos/` | 3 tiny standalone demos: IR + recommender, chatbot, encoder–decoder |
| `tests/` | unit + API tests (83: `test_core.py` + `test_chatbot.py`) |

---

## Person 1 — Preprocessing (poll: Preprocessing, 1 vote)

**Files:** `src/preprocessing.py`, `src/data.py`, `notebooks/01_text_preprocessing.ipynb`, `data/processed/`.

**Tasks**
1. Load `Fake.csv` / `True.csv`; audit source leakage (`subject`, dates, `(Reuters)`, boilerplate).
2. Implement `clean_light` (HTML, URLs, handles, dateline, boilerplate removed; case/punctuation kept) and
   `preprocess_heavy` (lowercase, stopwords, lemmatisation) for the classical models.
3. Apply quality filters: 20+ words, duplicate/conflicting duplicates removed, invalid dates dropped.
4. Build the **chronological, normalized-title-grouped** 70/15/15 split and write `split_manifest.json`.
5. Explain why a random split leaks the future and why title grouping prevents near-duplicate leakage.

**Deliverables:** `data/processed/{train,val,test}.csv`, `split_manifest.json`, notebook 01 with the leakage audit.

**Run / verify**
```bash
python app.py --rebuild-data --no-serve     # rebuilds the splits and retrains
python -m pytest tests -q                   # split/cleaning tests
```
Open `notebooks/01_text_preprocessing.ipynb` and run all cells.

**Presentation points:** the raw ISOT class imbalance and source bias; what was removed and why; the
train/val/test fake ratios (59.3% / 12.2% / 11.3%); why accuracy alone is misleading.

---

## Person 2 — Embedding (poll: Embedding, 1 vote)

**Files:** `notebooks/02_embeddings.ipynb`, `src/encoding.py`, `src/sbert_svm.py`, `results/embeddings/`.

**Tasks**
1. Train Word2Vec on the training corpus and compare mean vs TF-IDF-weighted document vectors.
2. Load GloVe 100d and Sentence-BERT (`all-MiniLM-L6-v2`), build document embeddings.
3. Train simple classifiers on each embedding; compare accuracy/F1/ROC-AUC/MCC.
4. Build the word + character TF-IDF encoder used by the baseline, and the calibrated SBERT + SVM model.
5. Explain why SBERT + SVM is evaluated with a validation-chosen threshold and cached embeddings are
   fingerprinted against the current split.

**Deliverables:** `results/embeddings/results_summary.csv`, `models/sbert_svm.joblib`,
`models/sbert_svm_metrics.json`, notebook 02.

**Run / verify**
```bash
python -m src.sbert_svm --reuse-existing-embeddings
```
(or run notebook 02; the first SBERT run downloads the model once).

**Presentation points:** Word2Vec vs GloVe vs SBERT; why contextual embeddings are stronger; the difference
between an embedding experiment and the serving model; SBERT + SVM test accuracy ≈ 0.9707 on the hard
chronological split.

---

## Person 3 — RNN model 1 (poll: RNN MODEL, 2 votes)

**Files:** `notebooks/03_rnn_models.ipynb`, `results/rnn/results_part1.csv`.

**Tasks**
1. Build the shared vocabulary/sequence pipeline (max 300 tokens, Word2Vec embedding matrix).
2. Train the **Simple RNN** with early stopping and class weights.
3. Record trainable parameters, epochs, training time, validation F1, test metrics.
4. Plot training/validation loss and inspect false positives/false negatives.
5. Compare with Person 4's stacked RNN and explain vanishing gradients.

**Deliverables:** Simple RNN metrics row, loss/error analysis in notebook 03.

**Run / verify:** open `notebooks/03_rnn_models.ipynb` → Run All. It writes
`results/rnn/results_part1.csv`.

**Presentation points:** what a recurrent hidden state is; why a simple RNN forgets long context; the
validation-F1 vs test-F1 difference (the notebook selects on validation only).

---

## Person 4 — RNN model 2 (poll: RNN MODEL, 2 votes)

**Files:** `notebooks/03_rnn_models.ipynb`, `src/birnn.py`, `models/best_model.pt.zip`,
`models/birnn_meta.json`.

**Tasks**
1. Train the **Stacked RNN (2 layers)** and compare it with Person 3's Simple RNN.
2. Keep the legacy BiRNN checkpoint reproducible via `src/birnn.py` (PyTorch); document that the web app
   deliberately does **not** load BiRNN, so the deployment stays lightweight.
3. Build the comparison table and accuracy-by-article-length plot.
4. Check that saved RNN results are not confused with the LSTM results.

**Deliverables:** stacked-RNN metrics, comparison table, BiRNN notes.

**Run / verify:** notebook 03; `python -m pytest tests -q` checks that the app ignores the BiRNN checkpoint.

**Presentation points:** stacked vs simple RNN; why the extra layer did not automatically improve test F1;
why BiRNN is kept as an experiment but excluded from serving.

---

## Person 5 — LSTM model and evaluation (poll: LSTM MODEL, 2 votes)

**Files:** `src/train.py`, `notebooks/04_lstm_model.ipynb`, `models/lstm_model.keras`,
`models/vocab.json`, `models/metrics.json`, `results/plots/`.

**Tasks**
1. Build the compact LSTM: `Embedding(64) → SpatialDropout → LSTM(48) → Dense(24) → sigmoid`.
2. Use class weights, early stopping, `ReduceLROnPlateau`; train on the chronological training split.
3. Fit **temperature scaling** and choose the decision threshold on validation only.
4. Evaluate once on test; write accuracy, balanced accuracy, macro-F1, F1, ROC-AUC, PR-AUC, Brier, MCC,
   confusion matrix, epochs and training time.
5. Generate `lstm_loss.png` and `roc.png`; explain overfitting and calibration.

**Deliverables:** `models/lstm_model.keras`, `models/vocab.json`, metrics in `models/metrics.json`,
`results/final_results.csv`, plots.

**Run / verify**
```bash
python app.py --retrain --epochs 15 --no-serve
python -m pytest tests -q
```

**Presentation points:** why LSTM beats a simple RNN; the effect of class imbalance (fake is only ~11% of
the test set); why we report macro-F1 and MCC, not only accuracy; the calibration/threshold step.

---

## Person 6 — Paper, improvement, and significance (poll: LSTM MODEL, 2 votes)

**Files:** `research_paper/paper/` (PDFs + `PAPER_STRUCTURE.md`), `research_paper/paper_replication.py`,
`research_paper/notebooks/05_research_paper_2026.ipynb`, `research_paper/results/`,
`src/improved_svm.py`, `docs/architecture.png`, `docs/paper_improvement.png`.

**Tasks**
1. Read and present the paper: **Dell'Oglio et al., “An Experimental Comparison of the Most Popular
   Approaches to Fake News Detection”, Information Sciences 2026** (arXiv:2603.25501).
2. Replicate its ISOT protocol: stratified 60/20/20, F1 metric, paper LR/SVM/NB hyper-parameters.
3. Run the ablation: cased word TF-IDF → + stylometric features → **cased character n-gram TF-IDF** →
   combined views.
4. Select the improvement on validation only; evaluate once on test; run McNemar, bootstrap 95% CI and
   5 split seeds.
5. Integrate the winner (`src/improved_svm.py`) into the project's chronological pipeline and the web app.
6. Explain honestly that ISOT is easy and the paper's cross-dataset results collapse; high in-domain
   accuracy is a style/artefact signal, not fact-checking.

**Deliverables:** `research_paper/results/replication_results.csv`, `significance.json`, `seed_runs.csv`,
`seed_summary.csv`, `f1_comparison.png`, notebook 05, `models/improved_svm.joblib`,
`models/improved_svm_metrics.json`, `docs/paper_improvement.png`.

**Run / verify**
```bash
python research_paper/paper_replication.py
python research_paper/paper_replication.py --seeds 43 44 45 46
python -m src.improved_svm          # chronological 70/15/15 serving model
```
Then open notebook 05 (it reads the saved results; set `RERUN=True` to recompute).

**Presentation points:** the paper's architecture and four experiment groups; why we compare on the same
split; the single change (cased character n-grams); the validation/test gap; the significance tests; the
limitations.

---

## Person 7 — Deployment (poll: Deployment, 1 vote)

**Files:** `app.py`, `index.html`, `src/recommender.py`, `src/chatbot.py`, `src/demo_data.py`, `tests/test_core.py`, `tests/test_chatbot.py`.

**Tasks**
1. Flask app: `/api/health`, `/api/metrics`, `/api/sample`, `/api/predict`, `/api/recommendations`, `/api/chat`.
2. Load all available models; choose the primary model by validation macro-F1; expose per-model
   probabilities, thresholds, top words/character n-grams, and disagreement warnings.
3. Build the self-contained UI: article form, verdict stamp, bars, explanations, similar-news list,
   metrics table, demo banner, error states.
4. Content-based recommendations: word-bigram TF-IDF + SBERT cosine when the verified cache exists.
5. Always-visible chat panel at the top of the main field (plus a round shortcut button bottom-right), wired to `/api/chat`: rules + TF-IDF FAQ retrieval + session frame ("tell me more" / "why?") + latest-analysis context ("Explain my last analysis"), Arabic + English, dark-mode and mobile support, no LLM and nothing stored on the server.
6. Test end-to-end and keep the app robust when a model or cache is missing.

**Deliverables:** working app at `http://127.0.0.1:5057`, API responses, passing tests (83), README instructions.

**Run / verify**
```bash
python app.py
python -m pytest tests -q
```
Then: load a random test article → Analyze → check verdict/models; Find similar news → check ranked list;
use the chat panel at the top of the main field (or click the round shortcut button) → ask "How accurate is the model?" → "tell me more" → "Explain my last analysis"
→ ask in Arabic "ما هي الدقة؟". Or run `python -m src.chatbot "How accurate is the model?"`.

**Presentation points:** one-command pipeline; why the app shows calibrated probabilities and warnings; why
there is no collaborative filtering (ISOT has no user-item ratings); how the recommendation feature maps to
the Recommender Systems lesson; how the in-page chat panel maps to the Chatbots lesson (rules → TF-IDF retrieval →
session frame → grounded answer from the FAQ / latest result, not a free-form LLM).

---

## Suggested timeline

| Week | Work | Owners |
|---|---|---|
| 1 | Data audit, cleaning, splits, notebook 01 | Person 1; everyone reviews |
| 2 | Embeddings, SBERT + SVM, Simple/Stacked RNN | Persons 2, 3, 4 |
| 3 | LSTM training/calibration, paper replication/improvement | Persons 5, 6 |
| 4 | Web app, tests, diagrams, report, rehearsal | Person 7 + everyone |

## Presentation order (10–12 minutes)

1. **Person 1** — problem, dataset, leakage, split (2 min)
2. **Person 2** — embeddings and SBERT + SVM (1.5 min)
3. **Persons 3–4** — RNN models and comparison (2 min)
4. **Person 5** — LSTM architecture, calibration, results (2 min)
5. **Person 6** — paper, improvement, significance, limits (3 min)
6. **Person 7** — live web demo and API (1.5 min)

## Definition of done

- [ ] `python app.py` starts the app and all available models load without errors.
- [ ] `python -m pytest tests -q` passes.
- [ ] `models/metrics.json` contains baseline, LSTM, SBERT + SVM and the improved SVM.
- [ ] `research_paper/results/` contains replication, significance and seed results.
- [ ] Both architecture diagrams are included in the report.
- [ ] The three `lesson_demos/` scripts run (optional live extra for the NLP2 lesson coverage).
- [ ] Each person can explain their files, one design decision, and one limitation.
- [ ] The report repeats the honest limit: ISOT scores are style/artefact signals, not fact-checking.
