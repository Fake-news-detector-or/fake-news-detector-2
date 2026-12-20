# research_paper/ — 2026 paper, our replication, and our improvement (bonus evidence)

Everything about the 2026 paper lives here. Our winning model is also integrated into the main project:
`../src/improved_svm.py` (serving model), `../models/improved_svm.joblib`, `../app.py` + `../index.html`
(shown as a 4th model), and the one-file beginner version is `../simple_paper_demo.py`.

| Path | What it is |
|---|---|
| `paper/delloglio_2026_fake_news_comparison.pdf` | The 2026 paper (89 pages, arXiv:2603.25501) |
| `paper/PAPER_2026_SUMMARY.md` | One-page summary of the paper, its warnings and its protocol |
| `paper/PAPER_STRUCTURE.md` | Detailed section-by-section map of the paper |
| `paper/r2vc_2026_fact_checking.pdf` | Optional related reading (R2VC, 2026) — **not** a baseline |
| `paper_replication.py` | Full paper protocol: paper LR/SVM/NB + our ablations + McNemar + bootstrap + 5 seeds |
| `notebooks/05_research_paper_2026.ipynb` | Executed notebook that loads and explains all saved results (`RERUN=True` recomputes) |
| `results/replication_results.csv` | All test metrics, seed 42 (paper baselines + every our-variant) |
| `results/significance.json` | Paired comparison of Paper SVM vs our final model |
| `results/seed_runs.csv`, `seed_summary.csv` | Same comparison over 5 split seeds (42–46) |
| `results/f1_comparison.png` | Bar chart of the 5-seed mean F1 comparison |
| `results/paper_reported_isot.csv` | ISOT F1 values reported in the paper (raw ISOT, for reference only) |

## The paper

Pietro Dell'Oglio, Alessandro Bondielli, Francesco Marcelloni, Lucia C. Passaro,
*An Experimental Comparison of the Most Popular Approaches to Fake News Detection*,
**Information Sciences 2026**, doi:10.1016/j.ins.2026.123407, arXiv:2603.25501 (26 Mar 2026).

It compares 12 fake-news detection approaches on 10 datasets under one protocol. For ISOT (the same
dataset as our project) it uses a stratified 60/20/20 split and reports F1. Its main warning: ISOT is easy
and models trained on it collapse to about 0.50 F1 on other datasets.

## Our single structural improvement

- **Paper pipeline:** lower-cased word TF-IDF → linear classifier (LR / SVM / NB).
- **Our change (one thing):** keep capital letters and replace the TF-IDF view with **cased character
  n-gram TF-IDF** — `analyzer="char_wb"`, `ngram_range=(3, 5)`, `lowercase=False`, `min_df=3`,
  `max_features=200_000`, `sublinear_tf=True` — then the same linear SVM family (`LinearSVC` with
  `class_weight="balanced"`, plus Platt calibration for serving probabilities).
- **Why it fits the course:** it is the exact `TF-IDF → linear classifier` pipeline from the Text
  Classification lesson; only the feature view changes.
- **Ablations reported on the same split:** cased word 1–2 grams; + 10 stylometric features; cased char
  TF-IDF (final); combined word + style + char (char weight 0.4 and 0.7). `C` is chosen on validation only;
  the test split is scored once.

## Results (paper protocol, stratified 60/20/20, cleaned ISOT, test = 7,718 articles)

### Seed 42 (the main table)

| Model | Accuracy | Test F1 | Test errors |
|---|---:|---:|---:|
| Paper LR (word TF-IDF) | 0.9841 | 0.9823 | 123 |
| Paper SVM (word TF-IDF) | 0.9842 | 0.9824 | 122 |
| Paper NB (word TF-IDF) | 0.9328 | 0.9260 | 519 |
| Ours LR (cased char TF-IDF) | 0.9981 | 0.9978 | 15 |
| Ours SVM (cased word TF-IDF) | 0.9940 | 0.9934 | — |
| Ours SVM (cased word + style) | 0.9968 | 0.9964 | — |
| Ours SVM (word + style + char 0.4) | 0.9973 | 0.9970 | — |
| Ours SVM (word + style + char 0.7) | 0.9979 | 0.9977 | — |
| **Ours SVM (cased char TF-IDF) — final** | **0.9983** | **0.9981** | **13** |

Test errors for ours LR char: `(1 - 0.9981) * 7718 ≈ 15`; for the combined variants only accuracy/F1 are
shown here because exact error counts are in `results/replication_results.csv`.

### Significance: Paper SVM vs our final model (seed 42)

- F1 gain: **+0.01571**; 95 % paired-bootstrap CI **[+0.01272, +0.01885]**.
- McNemar exact test: **p = 9.245 × 10⁻²⁹**; only-baseline-correct = 4, only-improved-correct = 113.
- Errors: **122 → 13**.

### Stability over 5 split seeds (42–46)

| Model | Mean test F1 ± std | Mean accuracy ± std | Mean MCC ± std |
|---|---:|---:|---:|
| Paper SVM (word TF-IDF) | 0.9817 ± 0.0018 | 0.9835 ± 0.0016 | 0.9668 ± 0.0033 |
| Ours SVM (cased word) | 0.9934 ± 0.0008 | 0.9940 ± 0.0007 | 0.9880 ± 0.0015 |
| Ours SVM (cased word + style) | 0.9959 ± 0.0009 | 0.9963 ± 0.0008 | 0.9926 ± 0.0015 |
| **Ours SVM (cased char) — final** | **0.9985 ± 0.0006** | **0.9986 ± 0.0005** | **0.9972 ± 0.0010** |

Per-seed test errors of our final model: 13, 16, 6, 8, 10 (mean 10.6).

## Beginner one-file version

`../simple_paper_demo.py` runs the same idea on the same 60/20/20 split in about 2 minutes with default
`LinearSVC(C=1)` for both models (so its numbers differ slightly from the tuned protocol above):
Paper-style baseline F1 0.9840 (111 errors) vs cased char TF-IDF F1 0.9984 (11 errors).

## What we can and cannot claim

- **Can say:** we replicated the paper's ISOT traditional-ML protocol on the same fair split and improved its
  pipeline with one structural change; the gain is large, statistically significant and stable over 5 seeds.
- **Must say:** the paper reports .99/1.0 on raw ISOT; our data is leakage-cleaned, so the two are not directly
  comparable. The paper's CNN / BiLSTM / BERT / DeBERTa models and its other 9 datasets were **not**
  reproduced. ISOT scores measure style/source artifacts; we ran **no cross-dataset test**, and the paper
  itself shows cross-dataset F1 collapses to about 0.50.

## How to run

```bash
python simple_paper_demo.py                                    # ~2 min, readable, baseline vs improvement
python research_paper/paper_replication.py                     # seed 42, full ablation + stats (~10 min)
python research_paper/paper_replication.py --seeds 43 44 45 46 # extra seeds (already saved)
# then open research_paper/notebooks/05_research_paper_2026.ipynb (already executed)
```

Needs only numpy, pandas, scikit-learn, scipy, matplotlib (all already installed for the project).
