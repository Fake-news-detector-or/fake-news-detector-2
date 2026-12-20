"""Replication of the 2026 paper's ISOT pipeline on OUR cleaned data + our improvement.

Paper: Dell'Oglio, Bondielli, Marcelloni, Passaro (2026), "An Experimental Comparison of the Most Popular
Approaches to Fake News Detection", Information Sciences, doi:10.1016/j.ins.2026.123407, arXiv:2603.25501.

What it does (everything uses ONLY the project's cleaned data in data/processed/):
  1. Paper protocol: stratified 60/20/20 train/val/test split.
  2. Paper baselines (lower-cased word TF-IDF + LR / SVM / NB) with the paper's best ISOT
     hyper-parameters (paper, Appendix B).
  3. Ablation of our structural change, selected on the VALIDATION set only, then evaluated once on TEST:
       a) keep letter case + word 1-2 grams + sublinear TF
       b) add 10 cheap stylometric features (caps ratio, "!" / "?" rate, quotes, digits, ...)
       c) cased character n-gram TF-IDF (char_wb 3-5 grams)  <- our main improvement
       d) combined word + style + char views (0.4 / 0.7 char weight)  <- extra ablation
     The main improved model is cased character TF-IDF + Linear SVM: it was the best variant
     on validation macro-F1 and is also the simplest single change to the paper's feature view.
  4. Fair comparison: same split, McNemar test, bootstrap 95% CI of the F1 gain, repeated over several split seeds.

Usage (from the project root):
    python research_paper/paper_replication.py                 # seed 42, full ablation (~10-12 min)
    python research_paper/paper_replication.py --seeds 43 44 45 46   # extra seeds, SVM variants only
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results"
BASE_MODEL, IMPROVED_MODEL = "Paper SVM (TF-IDF)", "Ours SVM (char cased)"
SEED_MODELS = ["Paper SVM (TF-IDF)", "Ours SVM (cased)", "Ours SVM (cased+style)", "Ours SVM (char cased)"]
SVM_GRID, LR_GRID = [0.5, 1.0, 2.0, 4.0], [2.0, 10.0, 30.0, 100.0]


def load(proc_dir=ROOT / "data" / "processed"):
    df = pd.concat([pd.read_csv(Path(proc_dir) / f"{n}.csv") for n in ("train", "val", "test")], ignore_index=True).fillna("")
    return df


def paper_split(df, seed):
    """Paper protocol: stratified 60% train / 20% val / 20% test."""
    tv, te = train_test_split(df, test_size=0.20, stratify=df.label, random_state=seed)
    tr, va = train_test_split(tv, test_size=0.25, stratify=tv.label, random_state=seed)
    return tr, va, te


def style_features(s):
    w = s.split(); n = max(len(w), 1); L = max(len(s), 1)
    return [np.log1p(len(w)), sum(c.isupper() for c in s) / L, sum(1 for x in w if x.isupper() and len(x) > 1) / n,
            s.count("!") / n, s.count("?") / n, s.count('"') / n, sum(c.isdigit() for c in s) / L, s.count("...") / n,
            sum(1 for x in w if x[:1].isupper()) / n, float(np.mean([len(x) for x in w])) if w else 0.0]


def metrics(y, pred, score):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, score), "mcc": matthews_corrcoef(y, pred)}


def score_of(clf, X):
    return clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X)


def mcnemar_exact(y, p_a, p_b):
    a_ok, b_ok = p_a == y, p_b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())      # only A right / only B right
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"only_baseline_correct": n01, "only_improved_correct": n10, "p_value": float(p)}


def bootstrap_f1_gain(y, p_a, p_b, n=2000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); d = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        d.append(f1_score(y[s], p_b[s]) - f1_score(y[s], p_a[s]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def tune_and_eval(name, make, grid, A, ytr, B, yva, C_, yte, res, preds):
    """Choose C on validation F1 only, then evaluate the chosen classifier once on test."""
    best = None
    for c in grid:
        clf = make(c).fit(A, ytr)
        pv = clf.predict(B)
        key = (f1_score(yva, pv), accuracy_score(yva, pv))
        if best is None or key > best[0]:
            best = (key, c, clf)
    (f1v, accv), c, clf = best
    p = clf.predict(C_)
    m = metrics(yte, p, score_of(clf, C_))
    m.update(val_f1=f1v, val_acc=accv, C=c)
    res[name] = m; preds[name] = p
    print(f"    {name:36s} C={c:<5} valF1={f1v:.4f} | test acc={m['accuracy']:.4f} F1={m['f1']:.4f} "
          f"errors={int((p != yte).sum())}", flush=True)
    return m


def run_seed(df, S, seed, full=True):
    tr, va, te = paper_split(df, seed)
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values
    Str, Sva, Ste = S[tr.index], S[va.index], S[te.index]
    res, preds = {}, {}
    svm = lambda c: LinearSVC(C=c, dual="auto", max_iter=10000, random_state=42)
    lr = lambda c: LogisticRegression(C=c, max_iter=2000, random_state=42)

    # ---- 1) paper baselines: default TF-IDF (lower-cased), paper's best ISOT hyper-parameters
    t0 = time.time(); vb = TfidfVectorizer(); Xtr, Xva, Xte = (vb.fit_transform(tr.content_clean), vb.transform(va.content_clean), vb.transform(te.content_clean))
    paper = {"Paper LR (TF-IDF)": LogisticRegression(penalty=None, solver="lbfgs", max_iter=300),
             "Paper SVM (TF-IDF)": LinearSVC(penalty="l1", loss="squared_hinge", dual=False, C=1.0),
             "Paper NB (TF-IDF)": MultinomialNB(alpha=0.01, fit_prior=True)}
    if not full:
        paper = {k: v for k, v in paper.items() if "SVM" in k}
    for name, clf in paper.items():
        clf.fit(Xtr, ytr); p = clf.predict(Xte); res[name] = metrics(yte, p, score_of(clf, Xte)); preds[name] = p
    print(f"  [seed {seed}] paper baselines done ({time.time()-t0:.0f}s)", flush=True)

    # ---- 2) cased word TF-IDF (+ optional stylometric block), ablation intermediates
    t0 = time.time(); vc = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, lowercase=False)
    Wtr, Wva, Wte = vc.fit_transform(tr.content_clean), vc.transform(va.content_clean), vc.transform(te.content_clean)
    tune_and_eval("Ours SVM (cased)", svm, SVM_GRID, Wtr, ytr, Wva, yva, Wte, yte, res, preds)
    if full:
        tune_and_eval("Ours LR (cased)", lr, LR_GRID, Wtr, ytr, Wva, yva, Wte, yte, res, preds)
    sc = StandardScaler().fit(Str)
    with_style = lambda X, St: sp.hstack([X, sp.csr_matrix(sc.transform(St) * 0.3)]).tocsr()
    Mtr, Mva, Mte = with_style(Wtr, Str), with_style(Wva, Sva), with_style(Wte, Ste)
    tune_and_eval("Ours SVM (cased+style)", svm, SVM_GRID, Mtr, ytr, Mva, yva, Mte, yte, res, preds)
    if full:
        tune_and_eval("Ours LR (cased+style)", lr, LR_GRID, Mtr, ytr, Mva, yva, Mte, yte, res, preds)
    print(f"  [seed {seed}] cased word / style variants done ({time.time()-t0:.0f}s)", flush=True)

    # ---- 3) our main improvement: cased character n-gram TF-IDF (single structural change)
    t0 = time.time()
    vch = TfidfVectorizer(analyzer="char_wb", lowercase=False, ngram_range=(3, 5), min_df=3,
                          sublinear_tf=True, max_features=200000)
    Ctr, Cva, Cte = vch.fit_transform(tr.content_clean), vch.transform(va.content_clean), vch.transform(te.content_clean)
    print(f"  [seed {seed}] char TF-IDF {Ctr.shape} ({time.time()-t0:.0f}s)", flush=True)
    tune_and_eval(IMPROVED_MODEL, svm, SVM_GRID, Ctr, ytr, Cva, yva, Cte, yte, res, preds)
    if full:
        tune_and_eval("Ours LR (char cased)", lr, LR_GRID, Ctr, ytr, Cva, yva, Cte, yte, res, preds)

    # ---- 4) extra ablation (seed 42 only): combined word + style + char views
    if full:
        t0 = time.time()
        for wchar in (0.4, 0.7):
            Htr = sp.hstack([Mtr, Ctr * wchar]).tocsr()
            Hva = sp.hstack([Mva, Cva * wchar]).tocsr()
            Hte = sp.hstack([Mte, Cte * wchar]).tocsr()
            tune_and_eval(f"Ours SVM (word+style+char{wchar})", svm, [1.0, 2.0, 4.0],
                          Htr, ytr, Hva, yva, Hte, yte, res, preds)
            del Htr, Hva, Hte
        print(f"  [seed {seed}] hybrid ablation done ({time.time()-t0:.0f}s)", flush=True)
    return res, preds, yte


def refresh_summary():
    """Write seed_summary.csv and f1_comparison.png from whatever seeds are in seed_runs.csv."""
    runs_path = OUT / "seed_runs.csv"
    if not runs_path.exists():
        return
    runs = pd.read_csv(runs_path)
    runs = runs[runs.model.isin(SEED_MODELS)]
    if runs.empty:
        return
    order = [m for m in SEED_MODELS if m in set(runs.model)]
    agg = runs.groupby("model")[["accuracy", "f1", "mcc"]].agg(["mean", "std"]).reindex(order)
    agg.round(4).to_csv(OUT / "seed_summary.csv")
    print(agg.round(4))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        means, stds = agg[("f1", "mean")].values, agg[("f1", "std")].fillna(0).values
        labels = ["Paper SVM\n(word TF-IDF)", "Ours: cased\nword TF-IDF", "Ours: cased word\n+ style", "Ours: cased\nchar TF-IDF"]
        colors = ["#94a3b8", "#93c5fd", "#c4b5fd", "#10b981"]
        x = np.arange(len(order))
        ax.bar(x, means, yerr=stds, capsize=4, color=colors[:len(order)], edgecolor="#1f2937", linewidth=0.8)
        for xi, m in zip(x, means):
            ax.text(xi, m + 0.0012, f"{m:.4f}", ha="center", fontsize=9, fontweight="bold")
        ax.axhline(0.99, color="#b91c1c", linestyle="--", linewidth=1)
        ax.text(len(order) - 0.45, 0.9903, "paper-table SVM F1 0.99 (raw ISOT)", color="#b91c1c", fontsize=7.5, ha="right")
        ax.set_xticks(x); ax.set_xticklabels(labels[:len(order)], fontsize=8.5)
        ax.set_ylim(0.975, 1.002); ax.set_ylabel("Test F1 (mean ± std over split seeds)")
        ax.set_title("Paper protocol (60/20/20, leakage-cleaned ISOT): ablation of our improvement")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        fig.savefig(OUT / "f1_comparison.png", dpi=150); plt.close(fig)
    except Exception as exc:
        print("  (plot skipped:", type(exc).__name__, exc, ")")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[42]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(); print("articles:", len(df)); S = np.array([style_features(s) for s in df.content_clean])
    for seed in a.seeds:
        full = seed == 42
        res, preds, yte = run_seed(df, S, seed, full=full)
        rows = pd.DataFrame(res).T
        if full:
            cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "mcc", "val_f1", "val_acc", "C"]
            rows[cols].round(4).to_csv(OUT / "replication_results.csv")
            base, best = BASE_MODEL, IMPROVED_MODEL
            sig = {"comparison": f"{base} vs {best}", "n_test": int(len(yte)),
                   "f1_baseline": float(rows.loc[base, "f1"]), "f1_improved": float(rows.loc[best, "f1"]),
                   "f1_gain": float(rows.loc[best, "f1"] - rows.loc[base, "f1"]),
                   "bootstrap_95ci_f1_gain": bootstrap_f1_gain(yte, preds[base], preds[best]),
                   "mcnemar_exact": mcnemar_exact(yte, preds[base], preds[best]),
                   "errors_baseline": int((preds[base] != yte).sum()),
                   "errors_improved": int((preds[best] != yte).sum())}
            json.dump(sig, open(OUT / "significance.json", "w"), indent=1); print(json.dumps(sig, indent=1))
            print(rows[["accuracy", "precision", "recall", "f1", "roc_auc", "mcc", "val_f1", "C"]].round(4))
        f = OUT / "seed_runs.csv"
        keep = rows.loc[[i for i in SEED_MODELS if i in rows.index], ["accuracy", "f1", "mcc"]].copy()
        keep.insert(0, "seed", seed); keep.index.name = "model"
        keep = keep.reset_index(); old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        pd.concat([old[old.seed != seed] if len(old) else old, keep]).round(4).to_csv(f, index=False)
        refresh_summary()


if __name__ == "__main__":
    main()
