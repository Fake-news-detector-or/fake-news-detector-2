# The 2026 paper this project is built on

**An Experimental Comparison of the Most Popular Approaches to Fake News Detection**
Pietro Dell'Oglio, Alessandro Bondielli, Francesco Marcelloni, Lucia C. Passaro (University of Pisa)
*Information Sciences*, 2026 — doi: https://doi.org/10.1016/j.ins.2026.123407
Preprint: arXiv:2603.25501 (26 Mar 2026) — https://arxiv.org/abs/2603.25501

**Downloaded copy:** `delloglio_2026_fake_news_comparison.pdf` (89 pages, arXiv preprint, CC BY-NC-ND 4.0).
The PDF is kept for academic study; it is not modified or redistributed outside the project.

## Why this paper fits our project
It uses the **same dataset (ISOT)** and the **same model families** as our project, under one unified protocol.

| Paper family | Paper models | Where it lives in our project |
|---|---|---|
| Traditional ML on TF-IDF | LR, SVM, NB | `baseline.pkl` (TF-IDF + LR), `src/train.py`, `src/improved_svm.py` |
| DL trained from scratch | CNN, BiLSTM (Word2Vec), CNN-BERT | LSTM (`lstm_model.keras`), BiRNN (`best_model.pt.zip`), notebooks 02–04 |
| Fine-tuned Transformers | BERT, DeBERTa | not in the project (optional cell in notebook 05) |

## The paper's protocol (what we copy)
* Binary task (Fake = 1 / Real = 0), text only, English.
* Datasets without official splits: **stratified 60 % train / 20 % val / 20 % test**.
* Hyper-parameters tuned once per dataset on the validation split (Optuna). Best ISOT values (paper, Appendix B):
  LR: no penalty, lbfgs — SVM: L1 penalty, C=1, squared hinge, dual=False — NB: alpha=0.01, fit_prior=True.
* Main metric: **F1**. Neural models are repeated over 5 seeds.
* Cased BERT is used because “capitalization can be a relevant signal for fake news detection” (Sec. 3.2).

## What the paper reports for ISOT (Table 5, dataset-specific F1)
LR .99 — SVM .99 — NB .96 — CNN .96 — BiLSTM .97 — CNN-BERT .99 — BERT 1.0 — DeBERTa 1.0
(see `../results/paper_reported_isot.csv`).

## The paper's own warnings (we repeat them in our report)
* ISOT is “relatively simple”; the paper notes it “contains strong, dataset-specific artifacts”.
* Models trained on one dataset collapse on others (cross-dataset median F1 about 0.50–0.53), so high in-domain
  scores do **not** prove the model detects falsehood.
* Their ISOT numbers come from the raw dataset. **Our data has Reuters datelines/boilerplate removed**, so the paper's
  numbers are a reference, not a number to “beat” directly. The fair comparison is paper-pipeline vs our change on
  the *same* split.

## Our single improvement (the “new information”)
The paper's default TF-IDF lower-cases text and uses word tokens, which throws away capitalisation — even though the
paper itself says case is a fake-news signal. We keep the exact `TF-IDF → linear SVM` pipeline from the Text
Classification lesson and change **one** thing: use **cased character n-gram TF-IDF** (`char_wb`, 3–5 characters,
`min_df=3`, 200k features, sublinear TF) instead of word tokens. Character n-grams capture case, punctuation,
suffixes, morphology, typos, and formatting.

We also report an ablation (cased words → + 10 stylometric features → combined word/style/char views) and compare
all variants on the same 60/20/20 split with McNemar's exact test, a paired bootstrap 95 % CI, and 5 split seeds.
The improved model is selected on validation macro-F1 only; the test split is used once. See
`../results/replication_results.csv`, `../results/significance.json`, `../results/seed_summary.csv`, and
`notebooks/05_research_paper_2026.ipynb`.

## Optional related reading (not a baseline)
`r2vc_2026_fact_checking.pdf` — D. Dixit, P. Pandey, *R2VC: Modular Fact-Checking with Retrieval, Verification, and
Confidence Calibration*, arXiv:2609.11955 (2026). It is useful for the “retrieval + verification + calibration +
abstention” discussion and the future-work slide; it does not evaluate ISOT and is **not** used as a baseline.
