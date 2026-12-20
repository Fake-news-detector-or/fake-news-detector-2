"""Draw the two architecture diagrams used in the report and the paper (docs/*.png)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DOCS = Path(__file__).resolve().parent
INK, MUTE = "#16202b", "#4b5a68"
C_PRE, C_EMB, C_RNN, C_LSTM, C_DEP, C_PAPER = "#dbeafe", "#ede9fe", "#dcfce7", "#fef3c7", "#fce7f3", "#ffedd5"
EDGE = "#334155"


def box(ax, x, y, w, h, title, body="", fc="#fff", ts=11, bs=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                linewidth=1.4, edgecolor=EDGE, facecolor=fc, zorder=2))
    if body:
        ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=ts, fontweight="bold", color=INK, zorder=3)
        ax.text(x + w / 2, y + h - 0.065, body, ha="center", va="top", fontsize=bs, color=INK, zorder=3, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=INK, zorder=3)


def arrow(ax, p1, p2, color=EDGE, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, linewidth=1.5,
                                 color=color, connectionstyle=f"arc3,rad={rad}", zorder=1))


def overall():
    fig, ax = plt.subplots(figsize=(16, 9.2), dpi=150)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.972, "Fake News Detector — system architecture (7-person team)", ha="center", fontsize=17, fontweight="bold", color=INK)
    ax.text(0.5, 0.943, "Course pipeline: preprocessing → features/embeddings → sequence models → evaluation → web app.  Labels: 1 = fake, 0 = real.",
            ha="center", fontsize=9.5, color=MUTE)

    # Row 1: data -> preprocessing -> split
    box(ax, 0.02, 0.70, 0.20, 0.17, "ISOT raw data", "Fake.csv  (23,481)\nTrue.csv  (21,417)\ntitle · text · subject · date", "#e2e8f0", 11, 9)
    box(ax, 0.27, 0.66, 0.30, 0.25, "1 · Preprocessing  (Person 1)",
        "clean_light: HTML, URLs, @handles,\nReuters dateline, boilerplate (leakage)\n→ filters: 20+ words, dedupe, conflicts\n→ preprocess_heavy: lowercase + lemma\n→ split 70/15/15 chronological,\ntitle-grouped (seed 42, manifest)",
        C_PRE, 11, 8.7)
    box(ax, 0.65, 0.68, 0.33, 0.21, "Processed data  (38,586 articles)",
        "data/processed/{train,val,test}.csv\ncontent_clean (keeps case / punctuation)\ntext_proc (lowercased, lemmatised)\n+ split_manifest.json\nTrain 27,051 · Val 5,802 · Test 5,733", "#e2e8f0", 10.5, 8.7)
    arrow(ax, (0.22, 0.785), (0.27, 0.785)); arrow(ax, (0.57, 0.785), (0.65, 0.785))

    # Row 2: four branches (embedding, RNN, LSTM, paper)
    y2, h2 = 0.36, 0.25
    box(ax, 0.02, y2, 0.25, h2, "2 · Embedding  (Person 2)",
        "Word2Vec (mean / TF-IDF weighted)\nGloVe 100d · SBERT MiniLM (384d)\n→ simple classifiers (notebook 02)\n\n+ LSTM text encoder (vocab 12k,\nmax 300 tokens)\n+ SBERT + SVM serving model\n(calibrated threshold on validation)",
        C_EMB, 10.5, 8.3)
    box(ax, 0.30, y2, 0.20, h2, "3–4 · RNN models",
        "Persons 3 & 4\n\nSimple RNN\nStacked RNN (2 layers)\nBiRNN (checkpoint kept)\n\nFrozen Word2Vec\nembeddings, 15 epochs",
        C_RNN, 10.5, 8.3)
    box(ax, 0.53, y2, 0.22, h2, "5–6 · LSTM + evaluation",
        "Persons 5 & 6\n\nEmbedding(64) → LSTM(48)\n→ Dropout → Dense(24)\n→ sigmoid\n\nEarly stopping, class weights,\ntemperature scaling, threshold\nchosen on validation only",
        C_LSTM, 10.5, 8.3)
    box(ax, 0.78, y2, 0.20, h2, "6 · Paper + improvement",
        "Dell'Oglio et al. 2026\n60/20/20 split, F1\nLR · SVM · NB baselines\n\nOur improved SVM:\ncased char n-gram TF-IDF\n(one change) + Linear SVM\nMcNemar + bootstrap + 5 seeds",
        C_PAPER, 10.5, 8.3)

    # arrows from processed data down to branches
    for x in (0.145, 0.40, 0.64, 0.88):
        arrow(ax, (x, 0.68), (x, y2 + h2))
    # arrows between branches lightly
    arrow(ax, (0.27, 0.485), (0.30, 0.485))  # Word2Vec embeddings feed the RNN models

    # Row 3: evaluation + deployment
    y3, h3 = 0.048, 0.275
    box(ax, 0.02, y3, 0.44, h3, "Evaluation & saving  (Persons 5–6)",
        "Validation chooses: C, decision threshold, temperature.  Test is used once.\nMetrics: accuracy · precision · recall · F1 · macro F1 · ROC-AUC · PR-AUC · MCC\nOutputs: models/{baseline.pkl, lstm_model.keras, vocab.json, sbert_svm.joblib,\n                improved_svm.joblib, metrics.json}\nresults/final_results.csv · plots/{lstm_loss, roc}.png\nresearch_paper/results/*  (paper protocol, significance, seeds)",
        "#e2e8f0", 11, 8.4)
    box(ax, 0.49, y3, 0.24, h3, "7 · Deployment  (Person 7)",
        "app.py  —  Flask API\n/api/health · /api/metrics\n/api/sample · /api/predict\n/api/recommendations\n\nindex.html — single page:\nverdict, confidence bars,\ntop words, similar news,\nmetrics table (no JS build)",
        C_DEP, 11, 8.4)
    box(ax, 0.76, y3, 0.22, h3, "User sees",
        "Verdict: likely REAL / FAKE\nper-model probabilities\n+ agreement warning\ntop words / char n-grams\n(linear models only)\n5 similar dataset articles\n(content-based cosine;\nSBERT + TF-IDF — lesson 3)\n\"style signal, not a fact-check\"",
        "#ffffff", 11, 7.9)

    arrow(ax, (0.24, y3 + h3), (0.24, 0.36)); arrow(ax, (0.44, y3 + h3 / 2), (0.49, y3 + h3 / 2))
    arrow(ax, (0.73, y3 + h3 / 2), (0.76, y3 + h3 / 2))

    ax.text(0.5, 0.014, "Course lessons used: Text Classification (preprocessing, TF-IDF, Naive Bayes, Logistic Regression, evaluation)  ·  Embeddings & RNN/LSTM  ·  Content-based Recommender (cosine)  ·  Deployment",
            ha="center", fontsize=8.8, color=MUTE, style="italic")
    fig.savefig(DOCS / "architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def paper_model():
    fig, ax = plt.subplots(figsize=(15, 7.4), dpi=150)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.965, "Paper + improvement architecture — one change: lower-cased words → cased character n-grams",
            ha="center", fontsize=15, fontweight="bold", color=INK)
    ax.text(0.5, 0.925, "Same 60/20/20 ISOT split as Dell'Oglio et al. (2026)  ·  same cleaned data  ·  same linear classifier family",
            ha="center", fontsize=9.3, color=MUTE)

    # Baseline row
    ax.text(0.02, 0.85, "PAPER BASELINE  (what the paper's TF-IDF pipeline does)", fontsize=9.5, fontweight="bold", color=MUTE)
    box(ax, 0.02, 0.60, 0.17, 0.21, "content_clean", "cleaned article\ntitle + text", "#e2e8f0", 10, 8.6)
    box(ax, 0.22, 0.60, 0.19, 0.21, "TF-IDF (paper default)", "lower-cased\nword unigrams\n(lowercase=True)", "#e2e8f0", 10, 8.6)
    box(ax, 0.44, 0.60, 0.21, 0.21, "Linear classifiers", "SVM: L1, C=1, squared hinge\nLR: no penalty, lbfgs\nNB: alpha=0.01", "#e2e8f0", 10, 8.4)
    box(ax, 0.68, 0.60, 0.30, 0.21, "Paper-style test results (seed 42)",
        "SVM  acc 0.9842 · F1 0.9824 · 122 errors\nLR   acc 0.9841 · F1 0.9823\nNB   acc 0.9328 · F1 0.9260\n(test = 7,718; cleaned ISOT)",
        "#f1f5f9", 10, 8.4)
    for a, b in [((0.19, 0.705), (0.22, 0.705)), ((0.41, 0.705), (0.44, 0.705)), ((0.65, 0.705), (0.68, 0.705))]:
        arrow(ax, a, b)

    # Improved row
    ax.text(0.02, 0.53, "OUR IMPROVEMENT  (one structural change: only the TF-IDF view changes)", fontsize=9.5, fontweight="bold", color="#b45309")
    box(ax, 0.02, 0.21, 0.17, 0.28, "content_clean", "same cleaned\narticle\n(case and punctuation\nkept — no extra\npreprocessing)", C_EMB, 10, 8.4)
    box(ax, 0.21, 0.21, 0.26, 0.28, "Cased character TF-IDF",
        "char_wb, 3–5 characters\nlowercase=False (keep case!)\nmin_df=3 · max_features=200k\nsublinear_tf=True\n\nlearns punctuation, capitals,\nsuffixes, typos, formatting",
        C_EMB, 10, 8.2)
    box(ax, 0.49, 0.21, 0.21, 0.28, "Linear SVM (LinearSVC)",
        "C chosen on validation\nonly (winner: C=1.0)\n\nclassifies the sparse\ncharacter n-gram vector\n\nsame family as the course's\nText Classification TF-IDF → SVM",
        C_LSTM, 10, 7.9)
    box(ax, 0.72, 0.21, 0.26, 0.28, "Improved test results (seed 42)",
        "accuracy  0.9983   ·   F1  0.9981\n13 errors  (was 122 for Paper SVM)\n\nF1 gain  +0.0157\n95% bootstrap CI  [+0.0127, +0.0189]\nMcNemar exact p ≈ 9.2 × 10⁻²⁹\n5-seed mean F1 0.9985 ± 0.0006",
        "#fffbeb", 10, 8.3)
    for a, b in [((0.19, 0.35), (0.21, 0.35)), ((0.47, 0.35), (0.49, 0.35)), ((0.70, 0.35), (0.72, 0.35))]:
        arrow(ax, a, b)

    # arrow baseline -> improved
    arrow(ax, (0.50, 0.60), (0.50, 0.49))
    ax.text(0.51, 0.545, "same split & labels; compare fairly", fontsize=8.2, color=MUTE, ha="left")

    ax.text(0.5, 0.085, "Deployment: in the Flask app the same idea is saved as models/improved_svm.joblib (calibrated LinearSVM, threshold chosen on validation) and shown as a 4th model — on the chronological 70/15/15 test split: accuracy 0.9984, macro-F1 0.9961, 9 errors.",
            ha="center", fontsize=8.4, color=INK)
    ax.text(0.5, 0.035, "Related reading: R2VC (arXiv:2609.11955) — retrieve evidence → verify → calibrate confidence → abstain. Our web app reports calibrated probabilities and warnings instead of overconfident single scores.",
            ha="center", fontsize=8.2, color=MUTE, style="italic")
    fig.savefig(DOCS / "paper_improvement.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    overall()
    paper_model()
    print("saved", DOCS / "architecture.png", "and", DOCS / "paper_improvement.png")
