# Paper structure — Dell'Oglio et al. (2026)

**Full title:** *An Experimental Comparison of the Most Popular Approaches to Fake News Detection*
**Authors:** Pietro Dell'Oglio, Alessandro Bondielli, Francesco Marcelloni, Lucia C. Passaro (University of Pisa)
**Venue:** *Information Sciences* (2026), DOI: 10.1016/j.ins.2026.123407 — arXiv:2603.25501 [cs.CL], 26 Mar 2026
**Downloaded copy:** `delloglio_2026_fake_news_comparison.pdf` (89 pages — main paper + appendix, CC BY-NC-ND 4.0, preprint)
**Second reference (also downloaded):** `r2vc_2026_fact_checking.pdf` — *R2VC: Modular Fact-Checking with Retrieval, Verification, and Confidence Calibration* (Dixit & Pandey, 2026, arXiv:2609.11955)

> If you only present one paper, present **Dell'Oglio et al. (2026)** — it uses the same ISOT dataset and the same model families as our project. R2VC is optional related reading for the "verification / abstention" discussion.

---

## 1. Why this paper fits the project

- Same task: binary English text-only fake-news detection (Real = 0, Fake = 1).
- Same dataset: **ISOT** is one of the 10 datasets they benchmark.
- Same model families as our course project: **TF-IDF + Logistic Regression / SVM / Naive Bayes** (the exact classifiers from our Text Classification lesson) and deep learning (LSTM / BiLSTM).
- It gives us a concrete protocol to replicate (60/20/20 split, F1 metric) and a baseline to improve on.

## 2. The paper's architecture in one view (what the paper compares)

The paper is a **benchmark**, not a single new model. Its "architecture" is the evaluation protocol plus 12 model families:

```
                 ┌───────────────────────────── 10 datasets (ISOT, LIAR-PLUS, ...)
                 │
   Raw text ──► Preprocessing ──► Feature representation ──► Model family ──► Verdict
                 │               │
                 │               ├─ TF-IDF ───────────────► Traditional ML: Logistic Regression, SVM, Naive Bayes
                 │               ├─ Word2Vec 300d ─────────► Deep Learning: CNN, BiLSTM
                 │               ├─ BERT embeddings ───────► CNN-BERT
                 │               └─ Fine-tuning ───────────► Transformers: BERT (cased), DeBERTa
                 │                                          Cross-domain: MERMAID
                 └─ Zero/few-shot prompts ──────────────────► LLMs: LLaMa3-8B, Qwen3-32B, Zephyr-7B
```

**Four experimental groups (the paper's "results architecture"):**

| Group | Train | Test | Question it answers |
|---|---|---|---|
| E1 Dataset-Specific | one dataset | same dataset | How good are models **in-domain**? |
| E2 Cross-Dataset | one dataset | another dataset | Does performance survive **domain shift**? |
| E3 Mixed-Training | balanced mix of all datasets | one dataset | Can multi-domain training help? |
| E4 Leave-One-Dataset-Out | 9 datasets | the 10th | True unseen-domain generalisation |

**Protocol (Section 3):**
- 10 public datasets: Celebrity, CIDII, FakeVsSatire, FA-KES, Horne, Infodemic, **ISOT**, LIAR-PLUS, NDF, Politifact.
- Fixed splits: 60% train / 20% validation / 20% test, stratified (datasets with an official split keep it).
- Main metric: **F1**. Neural models repeated over 5 seeds; hyper-parameters tuned on validation (Optuna); BERT is **cased** because "capitalization can be a relevant signal for fake news detection" (Sec. 3.2).
- 12 approaches across 5 families (table above).

## 3. Section-by-section map of the PDF

| Section | Content |
|---|---|
| Abstract | Compares 12 approaches on 10 datasets; fine-tuned models are strong in-domain, weak cross-domain; labels are harmonised to Real/Fake. |
| 1. Introduction | Why fake news matters; lack of unified fair comparison. |
| 2. Related Work | Fake-news detection literature; traditional ML, DL, transformers, LLMs. |
| 3. Experimental Setup | 3.1 Datasets; 3.2 Tested approaches (12 models); experimental groups E1–E4. |
| 4. Results | 4.1 Dataset-Specific (Table 5: F1 per dataset per model); 4.2 Cross-Dataset; 4.3 Mixed-Training/Single-Test; 4.4 Leave-One-Dataset-Out. |
| 5. Overall Findings | Models are domain-sensitive; cross-domain scores collapse; LLMs and specialized architectures are more robust in some settings. |
| 6. Limitations | Only English, text-only; no time/publication control; LLM pre-training exposure; label meanings differ across datasets; no LLM-generated fake news. |
| 7. Conclusions and Future Work | Need generalisable models, external context, better protocols. |
| Appendix | Dataset details, hyper-parameters (Table B.2), extra result tables. |

## 4. Headline results the paper reports for ISOT (Table 5, dataset-specific F1)

| Family | Model | F1 on ISOT |
|---|---|---:|
| Traditional ML | Logistic Regression / SVM | 0.99 / 0.99 |
| Traditional ML | Naive Bayes | 0.96 |
| Deep learning | CNN / BiLSTM | 0.96 / 0.97 |
| Transformers | CNN-BERT / BERT / DeBERTa | 0.99 / 1.00 / 1.00 |
| LLMs (zero/few-shot) | e.g. LLaMa3-8B, Qwen3-32B | ≈ 0.73–0.88 |

Their **cross-dataset** median F1 drops to about **0.50–0.54** for models trained on one dataset. The paper itself says ISOT is "relatively simple" and "contains strong, dataset-specific artifacts". So a high ISOT score proves **in-domain style detection**, not general fact-checking.

## 5. What our project takes from this paper

1. **The protocol** — stratified 60/20/20 split and F1 as the main metric (in `research_paper/paper_replication.py` only; the web app uses our own chronological 70/15/15 split).
2. **The baseline models** — TF-IDF + LR / SVM / NB with the paper's ISOT hyper-parameters (Appendix B.2): LR (no penalty, lbfgs), SVM (L1, C=1, squared hinge, dual=False), NB (alpha=0.01, fit_prior=True), default lower-cased TF-IDF.
3. **The insight we build on** — the paper's choice of a **cased** BERT and the lesson's TF-IDF + linear classifiers.

## 6. Our improvement (the "new information" in our paper)

On the **same 60/20/20 split** and the **same cleaned data**, we keep the paper's fair baseline and change the feature view of its linear classifier. The main improvement is deliberately **one structural change**:

- **cased character n-gram TF-IDF** (`char_wb`, 3–5 characters, `min_df=3`, `max_features=200k`, sublinear TF) instead of lower-cased word TF-IDF,
- **Linear SVM**, with C tuned only on the validation split,
- one final evaluation on the untouched test split,
- significance with **McNemar's exact test** and a **paired bootstrap 95% CI**, repeated over **5 split seeds**.

Why character n-grams: the paper itself keeps case in BERT because capitalisation is a fake-news signal, but its TF-IDF baseline lower-cases and tokenises into words. Character n-grams keep case, punctuation, suffixes, morphology, typos, and formatting, and they can share statistical strength across related words.

We also report the ablation that led to this choice (all on the same split):

| Variant | Feature view |
|---|---|
| Paper SVM | lower-cased word TF-IDF |
| + cased words | cased word 1–2 grams, sublinear TF |
| + style | cased words + 10 stylometric features (log length, caps ratio, ALL-CAPS words, `!`, `?`, quotes, digits, `...`, capitalised words, mean word length) |
| + combined views | cased words + style + character n-grams (weight 0.4 / 0.7) |
| **Main: char cased** | **cased character n-grams only** |

This stays inside the lessons: **preprocessing → TF-IDF → linear classifier → evaluation** (the exact pipeline from `text_classification_sec1`), plus a paper-style comparison with Naive Bayes and the project's LSTM/SBERT experiments.

## 7. Honest claims (say this in the discussion)

- Say: "We replicated the paper's ISOT pipeline and improved it in-domain on the same split; the gain is significant and stable over 5 seeds."
- Do **not** say we beat the paper's 0.99/1.0 numbers — those are on raw ISOT, ours are on leakage-cleaned ISOT with different splits.
- Do **not** claim general fake-news detection — no cross-dataset test was run, and the paper itself shows models collapse under domain shift.
- The paper's CNN / BiLSTM / BERT / DeBERTa were not trained by us; the project's LSTM and SBERT+SVM are related but not identical to the paper's models.
