"""Build the final NLP2 presentation:
Fake News Detection on ISOT — 2026 paper replication, one structural improvement, deployment.

Run from the project root:
    python docs/make_presentation.py
Outputs:
    Fake_News_Detection_NLP2_Presentation.pptx
    docs/presentation_ablation.png  (chart asset used on slide 12)
"""
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

import ppt_kit as K

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Fake_News_Detection_NLP2_Presentation.pptx"
CHART = ROOT / "docs" / "presentation_ablation.png"
TOTAL = 17

K.make_chart(CHART)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def new_slide(bg=K.WHITE):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = K.rgb(bg)
    return s


def bg_rect(slide, x, y, w, h, color):
    return K.rect(slide, x, y, w, h, fill=color, line=None)


# ===========================================================================
# 01 — TITLE
# ===========================================================================
s = new_slide(K.NAVY)
# Decorative geometry on the right
K.circle(s, 9.25, 0.45, 5.7, K.NAVY_CARD)
K.circle(s, 9.95, 1.15, 4.3, None, K.NAVY_LINE, 1.4)
K.circle(s, 11.95, 0.9, 0.3, K.GREEN_BRIGHT)
K.circle(s, 9.5, 4.85, 0.18, "FBBF24")

# Result card
K.round_rect(s, 9.92, 2.03, 2.86, 1.8, fill="18365C", line=K.NAVY_LINE, radius=0.12)
K.text(s, 10.14, 2.2, 2.4, 0.2, "HELD-OUT TEST F1", size=8.5, color="93C5FD", bold=True, spacing=120)
K.text(s, 10.12, 2.42, 2.5, 0.68, "0.9981", size=35, color=K.WHITE, bold=True, line_spacing=0.95)
K.hline(s, 10.14, 3.15, 2.4, K.NAVY_LINE, 0.009)
K.text(s, 10.14, 3.25, 2.45, 0.42, "0.9824 baseline   ·   +0.0157 F1", size=9.3, color=K.GREEN_LINE)

K.round_rect(s, 10.38, 4.08, 2.1, 0.94, fill="0F2B4A", line=K.NAVY_LINE, radius=0.12)
K.text(s, 10.56, 4.2, 1.8, 0.38, "13 errors", size=17, color=K.GREEN_BRIGHT, bold=True)
K.text(s, 10.56, 4.6, 1.8, 0.22, "was 122 on 7,718 articles", size=8.6, color="CBD5E1")

# Left content
K.text(s, 0.86, 0.70, 7.9, 0.25, "NLP2  ·  DS411  ·  FINAL PROJECT PRESENTATION", size=10, color="7DD3FC", bold=True, spacing=180)
K.text(s, 0.84, 1.32, 8.2, 1.9, [
    {"runs": "Fake News Detection", "size": 43, "color": K.WHITE, "bold": True},
    {"runs": [{"text": "on "}, {"text": "ISOT", "color": K.GREEN_BRIGHT}], "size": 43, "color": K.WHITE, "bold": True},
], line_spacing=0.93)
K.text(s, 0.86, 3.36, 8.0, 0.6, "Replicating and improving a 2026 comparative research paper",
       size=18.5, color="CBD5E1")

# Paper card
K.round_rect(s, 0.85, 4.38, 8.05, 1.24, fill=K.NAVY_CARD, line=K.NAVY_LINE, radius=0.09)
K.rect(s, 0.85, 4.55, 0.065, 0.9, fill=K.BLUE, line=None)
K.text(s, 1.14, 4.54, 7.4, 0.22, "PAPER  ·  INFORMATION SCIENCES 2026", size=8.4, color="7DD3FC", bold=True, spacing=115)
K.text(s, 1.12, 4.78, 7.55, 0.34,
       "An Experimental Comparison of the Most Popular Approaches to Fake News Detection",
       size=11.6, color=K.WHITE, bold=True)
K.text(s, 1.12, 5.14, 7.5, 0.28,
       "Dell'Oglio, Bondielli, Marcelloni & Passaro   ·   doi:10.1016/j.ins.2026.123407   ·   arXiv:2603.25501",
       size=9.1, color="A8B8CE")

K.text(s, 0.86, 6.38, 8.0, 0.3, [
    {"runs": [{"text": "7-member team", "bold": True, "color": "E2E8F0"}, {"text": "     ·     "},
              {"text": "4 deployed models", "bold": True, "color": "E2E8F0"}, {"text": "     ·     "},
              {"text": "38,586 real ISOT articles", "bold": True, "color": "E2E8F0"}]}
], size=10.5, color="CBD5E1")
K.footer(s, 1, TOTAL, dark=True)
K.notes(s, """[~30 sec] Opening. Our project takes a 2026 research paper from Information Sciences, reproduces its classical ISOT pipeline, changes one structural part of that pipeline, and shows a large, statistically significant improvement. The same improved model is deployed in our Flask application, which also ships a small offline chat assistant. We also cover every available NLP2 lecture with three small standalone demos. Key headline: test F1 rises from 0.9824 to 0.9981 and errors drop from 122 to 13 on the same test set.""")


# ===========================================================================
# 02 — EXECUTIVE SUMMARY
# ===========================================================================
s = new_slide()
K.header(s, "EXECUTIVE SUMMARY", "The project in one slide", 2, TOTAL)
K.text(s, 0.65, 1.48, 12.0, 0.4, "A 2026 benchmark paper, replicated on real ISOT data — and improved with one structural change.",
       size=13.5, color=K.SLATE)

cards = [
    ("PAPER", "2026", "Information Sciences\narXiv:2603.25501", K.BLUE, K.BLUE_SOFT, 33),
    ("REAL DATA", "38,586", "cleaned ISOT articles\nfrom 44,898 raw rows", K.PURPLE, K.PURPLE_SOFT, 33),
    ("HEAD-TO-HEAD F1", "0.9824 → 0.9981", "paper-style SVM vs our\ncased character TF-IDF + SVM", K.GREEN, K.GREEN_SOFT, 21),
    ("STATISTICAL SIGNIFICANCE", "p ≈ 9.2 × 10⁻²⁹", "exact McNemar test\n122 → 13 test errors", K.AMBER, K.AMBER_SOFT, 19),
]
cw = (12.03 - 3 * 0.2) / 4
for i, (label, value, body, accent, soft, vsize) in enumerate(cards):
    cx = 0.65 + i * (cw + 0.2)
    K.round_rect(s, cx, 2.02, cw, 2.06, fill=K.WHITE, line=K.LINE, radius=0.07)
    K.rect(s, cx + 0.22, 2.24, 0.42, 0.06, fill=accent, line=None)
    K.text(s, cx + 0.22, 2.4, cw - 0.42, 0.2, label, size=8.2, color=K.MUTED, bold=True, spacing=85)
    K.text(s, cx + 0.22, 2.67, cw - 0.38, 0.58, value, size=vsize, color=K.NAVY, bold=True, line_spacing=0.92)
    K.text(s, cx + 0.22, 3.35, cw - 0.4, 0.56, body, size=10.3, color=K.SLATE, line_spacing=1.04)

# One structural change band
K.round_rect(s, 0.65, 4.3, 12.03, 2.0, fill=K.BLUE_SOFT, line=K.BLUE_LINE, radius=0.06)
K.text(s, 0.9, 4.5, 6.0, 0.22, "ONE STRUCTURAL CHANGE", size=8.7, color=K.BLUE, bold=True, spacing=125)
K.text(s, 0.9, 4.8, 11.55, 0.5, [
    {"runs": [
        {"text": "Lower-cased word TF-IDF", "color": K.SLATE},
        {"text": "   →   ", "color": K.BLUE, "bold": True},
        {"text": "Cased character 3–5-gram TF-IDF", "color": K.GREEN_DARK, "bold": True},
        {"text": "   ·   same Linear SVM   ·   same 60/20/20 split", "color": K.INK},
    ]}
], size=14.6, bold=True)
K.hline(s, 0.9, 5.43, 11.5, K.BLUE_LINE, 0.009)
K.text(s, 0.9, 5.58, 11.5, 0.5,
       "Tuned on validation only. Evaluated once on 7,718 held-out test articles. Stable across 5 random splits.",
       size=10.8, color=K.SLATE)
K.notes(s, """[~45 sec] Four numbers to remember. First, the paper is from 2026 and appeared in Information Sciences. Second, all results use real ISOT data: 38,586 cleaned articles out of 44,898 raw rows. Third, on the same 60/20/20 test set, F1 improves from 0.9824 to 0.9981. Fourth, the gain is not noise: exact McNemar p about 9.2 times 10 to the power minus 29, and errors fall from 122 to 13. The only pipeline change is the TF-IDF feature view: keep case and use character n-grams.""")


# ===========================================================================
# 03 — PAPER SELECTION
# ===========================================================================
s = new_slide()
K.header(s, "PAPER SELECTION", "Why we selected this 2026 paper", 3, TOTAL)

# Citation card
K.round_rect(s, 0.65, 1.55, 5.6, 4.98, fill=K.NAVY, line=None, radius=0.055)
K.pill(s, 0.97, 1.86, 2.08, 0.31, "REFERENCE PAPER · 2026", fill="16345A", color=K.GREEN_BRIGHT, line=K.NAVY_LINE, size=8.2, spacing=95)
K.text(s, 0.97, 2.36, 4.96, 1.5,
       "An Experimental Comparison of the Most Popular Approaches to Fake News Detection",
       size=19.5, color=K.WHITE, bold=True, line_spacing=1.0)
K.text(s, 0.97, 4.02, 4.95, 0.3, "Dell'Oglio  ·  Bondielli  ·  Marcelloni  ·  Passaro",
       size=11.2, color="CBD5E1")
K.text(s, 0.97, 4.4, 4.95, 0.28, "Information Sciences  ·  2026", size=11.5, color=K.GREEN_BRIGHT, bold=True)
K.text(s, 0.97, 4.78, 4.95, 0.44,
       "doi:10.1016/j.ins.2026.123407\narXiv:2603.25501", size=9.2, color="94A3B8", line_spacing=1.15)
K.hline(s, 0.97, 5.37, 4.95, K.NAVY_LINE, 0.009)
K.text(s, 0.97, 5.5, 4.9, 0.22, "WHY IT STANDS OUT", size=8.3, color="7DD3FC", bold=True, spacing=110)
K.text(s, 0.97, 5.77, 4.9, 0.62,
       "A single, well-defined benchmark protocol — with baselines simple enough to reproduce, audit and improve.",
       size=11.2, color="CBD5E1", line_spacing=1.08)

reasons = [
    ("01", "Direct NLP2 fit", "Binary text classification on real news articles: preprocessing, TF-IDF, linear models and evaluation metrics.", K.BLUE, K.BLUE_SOFT),
    ("02", "Fair, reproducible benchmark", "12 approaches × 10 datasets under one protocol: stratified 60/20/20 splits, F1 as the main metric, validation-only tuning.", K.PURPLE, K.PURPLE_SOFT),
    ("03", "Room for one clear contribution", "The classical baselines are fully specified — so we can change one stage of the pipeline and measure the effect fairly.", K.GREEN, K.GREEN_SOFT),
]
for i, (num, title, body, accent, soft) in enumerate(reasons):
    cy = 1.55 + i * 1.715
    K.round_rect(s, 6.5, cy, 6.18, 1.53, fill=K.WHITE, line=K.LINE, radius=0.07)
    K.round_rect(s, 6.77, cy + 0.27, 0.56, 0.56, fill=soft, line=None, radius=0.22)
    K.text(s, 6.77, cy + 0.34, 0.56, 0.38, num, size=13, color=accent, bold=True, align="c", anchor="middle")
    K.text(s, 7.55, cy + 0.23, 4.86, 0.3, title, size=13.5, color=K.NAVY, bold=True)
    K.text(s, 7.55, cy + 0.62, 4.88, 0.75, body, size=10.6, color=K.SLATE, line_spacing=1.08)
K.notes(s, """[~40 sec] Why this paper? It is a 2026 Information Sciences article, so it meets the date condition for the double bonus. It compares 12 popular approaches across 10 datasets under one fair protocol, using 60/20/20 splits and F1. Most importantly for us, its traditional TF-IDF baselines on ISOT are fully specified: we can reproduce them, identify one structural weakness, change it, and evaluate fairly. Our research question: can we improve the paper's own ISOT pipeline with one principled change?""")


# ===========================================================================
# 04 — WHAT THE PAPER SHOWS
# ===========================================================================
s = new_slide()
K.header(s, "WHAT THE PAPER SHOWS", "High in-domain scores — but they do not transfer", 4, TOTAL)

# Left card: ISOT paper-reported F1
K.round_rect(s, 0.65, 1.55, 6.05, 4.22, fill=K.WHITE, line=K.LINE, radius=0.055)
K.text(s, 0.9, 1.74, 5.5, 0.3, "Inside one dataset (E1)", size=13.5, color=K.NAVY, bold=True)
K.text(s, 0.9, 2.04, 5.55, 0.24, "ISOT test F1 reported by the paper (raw ISOT, Table 5)", size=9.4, color=K.MUTED)

paper_bars = [
    ("Logistic Regression", 0.99, "60A5FA"),
    ("Linear SVM", 0.99, "60A5FA"),
    ("Naive Bayes", 0.96, "60A5FA"),
    ("CNN", 0.96, "A78BFA"),
    ("BiLSTM", 0.97, "A78BFA"),
    ("CNN-BERT", 0.99, "34D399"),
    ("BERT (cased)", 1.00, "34D399"),
    ("DeBERTa", 1.00, "34D399"),
]
bar_y = 2.42
for label, val, col in paper_bars:
    K.text(s, 0.9, bar_y - 0.01, 1.55, 0.24, label, size=9.2, color=K.SLATE, align="r")
    bw = 2.78 * val
    K.rect(s, 2.58, bar_y + 0.035, bw, 0.16, fill=col, line=None)
    K.text(s, 2.58 + bw + 0.08, bar_y - 0.005, 0.55, 0.23, f"{val:.2f}", size=9.0, color=K.NAVY, bold=True)
    bar_y += 0.335
K.circle(s, 0.9, 5.32, 0.095, "60A5FA")
K.text(s, 1.05, 5.265, 1.35, 0.22, "Classical ML", size=8.2, color=K.MUTED)
K.circle(s, 2.15, 5.32, 0.095, "A78BFA")
K.text(s, 2.3, 5.265, 0.7, 0.22, "Deep", size=8.2, color=K.MUTED)
K.circle(s, 2.93, 5.32, 0.095, "34D399")
K.text(s, 3.08, 5.265, 1.35, 0.22, "Transformers", size=8.2, color=K.MUTED)

# Right card: cross-dataset drop
K.round_rect(s, 6.9, 1.55, 5.78, 4.22, fill=K.NAVY, line=None, radius=0.055)
K.text(s, 7.16, 1.78, 5.2, 0.3, "Across different datasets (E2 / E4)", size=13.5, color=K.WHITE, bold=True)
K.text(s, 7.16, 2.1, 5.2, 0.23, "Median test F1 when a model transfers to an unseen dataset", size=9.3, color="94A3B8")
K.text(s, 7.12, 2.45, 5.25, 0.85, "≈ 0.50–0.53", size=42, color="FBBF24", bold=True, line_spacing=0.95)
K.text(s, 7.16, 3.33, 5.2, 0.28, "F1 falls close to random guessing", size=11.5, color=K.WHITE, bold=True)
cross_points = [
    "Different sources, topics and writing styles",
    "Strong dataset-specific artifacts are learned",
    "High in-domain scores overstate real utility",
]
py = 3.9
for point in cross_points:
    K.circle(s, 7.18, py + 0.075, 0.07, K.GREEN_BRIGHT)
    K.text(s, 7.38, py, 4.95, 0.32, point, size=10.6, color="CBD5E1")
    py += 0.43

# Bottom warning
K.round_rect(s, 0.65, 5.96, 12.03, 0.75, fill=K.AMBER_SOFT, line=K.AMBER_LINE, radius=0.08)
K.circle(s, 0.88, 6.17, 0.32, "F59E0B")
K.text(s, 0.88, 6.2, 0.32, 0.24, "!", size=13, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 1.36, 6.14, 11.0, 0.42, [
    {"runs": [
        {"text": "Paper's warning: ", "bold": True, "color": K.AMBER},
        {"text": "ISOT is relatively easy and contains strong dataset-specific artifacts.", "color": K.INK},
    ]}
], size=11.0, anchor="middle")
K.notes(s, """[~45 sec] This is the central lesson of the paper. Inside one dataset, almost everything looks excellent: classical models and transformers reach 0.96 to 1.00 F1 on raw ISOT. But when a model is trained on one dataset and tested on another, median F1 drops to about 0.50 to 0.53. So high in-domain accuracy mostly shows that the model learned that dataset's writing style and source artifacts. That warning shapes how we report our own result: ours is also an in-domain result on cleaned ISOT, and we label it honestly.""")


# ===========================================================================
# 05 — DATA
# ===========================================================================
s = new_slide()
K.header(s, "DATA  ·  REAL ISOT ARTICLES", "From raw news to a leakage-aware dataset", 5, TOTAL)

# Left: pipeline
K.round_rect(s, 0.65, 1.55, 6.15, 4.95, fill=K.WHITE, line=K.LINE, radius=0.055)
K.text(s, 0.92, 1.74, 5.5, 0.23, "DATA PIPELINE", size=8.8, color=K.BLUE, bold=True, spacing=105)
K.text(s, 0.92, 2.01, 5.5, 0.28, "Real Kaggle files, cleaned and split once", size=12.2, color=K.NAVY, bold=True)

K.round_rect(s, 0.92, 2.47, 2.64, 0.82, fill=K.ROSE_SOFT, line=K.ROSE_LINE, radius=0.09)
K.text(s, 1.1, 2.59, 2.3, 0.25, "Fake.csv", size=12.5, color=K.ROSE, bold=True)
K.text(s, 1.1, 2.89, 2.3, 0.24, "23,481 raw articles", size=9.6, color=K.SLATE)
K.round_rect(s, 3.74, 2.47, 2.64, 0.82, fill=K.BLUE_SOFT, line=K.BLUE_LINE, radius=0.09)
K.text(s, 3.92, 2.59, 2.3, 0.25, "True.csv", size=12.5, color=K.BLUE_DARK, bold=True)
K.text(s, 3.92, 2.89, 2.3, 0.24, "21,417 raw articles", size=9.6, color=K.SLATE)
K.text(s, 0.92, 3.36, 5.48, 0.3, "↓     44,898 raw articles   →   clean_light   →   38,586 cleaned", size=11.3, color=K.NAVY, bold=True, align="c")

# Split bar
K.text(s, 0.92, 3.94, 5.46, 0.26, "Cleaned dataset · 38,586 labelled articles", size=10.8, color=K.NAVY, bold=True)
bar_w = 5.46
fw = bar_w * 17392 / 38586
rw = bar_w - fw
K.rect(s, 0.92, 4.27, fw - 0.02, 0.6, fill="FB7185", line=None)
K.rect(s, 0.92 + fw + 0.02, 4.27, rw - 0.02, 0.6, fill=K.GREEN, line=None)
K.text(s, 0.92, 4.38, fw - 0.02, 0.38, "17,392 fake · 45.1%", size=10.2, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 0.92 + fw + 0.02, 4.38, rw - 0.02, 0.38, "21,194 real · 54.9%", size=10.2, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 0.92, 4.99, 5.46, 0.42,
       "data/processed/{train,val,test}.csv\ncontent_clean keeps case + punctuation; text_proc is lowercase lemmas",
       size=8.7, color=K.MUTED, line_spacing=1.15)

# QA pills
pills = [("≥ 20 words", 1.22, K.BLUE_SOFT, K.BLUE_DARK, K.BLUE_LINE),
         ("deduplicated", 1.42, K.PURPLE_SOFT, K.PURPLE, K.PURPLE_LINE),
         ("no label conflicts", 1.72, K.GREEN_SOFT, K.GREEN_DARK, K.GREEN_LINE)]
px = 0.92
for label, pw, soft, col, ln in pills:
    K.pill(s, px, 5.62, pw, 0.34, label, fill=soft, color=col, line=ln, size=8.7, spacing=15)
    px += pw + 0.14

# Right: cleaning
K.round_rect(s, 6.98, 1.55, 5.7, 4.95, fill=K.SOFT, line=K.LINE, radius=0.055)
K.text(s, 7.25, 1.74, 5.0, 0.23, "LEAKAGE-AWARE CLEANING", size=8.8, color=K.BLUE, bold=True, spacing=105)
K.text(s, 7.25, 2.01, 5.1, 0.3, "Remove shortcuts. Keep the language.", size=12.2, color=K.NAVY, bold=True)

clean_items = [
    ("1", "Markup & links", "HTML tags, URLs and @handles removed", K.BLUE, K.BLUE_SOFT),
    ("2", "Source datelines", "Reuters datelines and repeated boilerplate stripped", K.PURPLE, K.PURPLE_SOFT),
    ("3", "Low-quality rows", "Under 20 words, duplicates, conflicts, invalid dates", K.AMBER, K.AMBER_SOFT),
    ("4", "Preserve real signal", "Capital letters and punctuation kept in content_clean", K.GREEN, K.GREEN_SOFT),
]
iy = 2.47
for num, title, desc, accent, soft in clean_items:
    K.circle(s, 7.25, iy + 0.02, 0.42, soft)
    K.text(s, 7.25, iy + 0.08, 0.42, 0.24, num, size=11, color=accent, bold=True, align="c")
    K.text(s, 7.85, iy - 0.01, 4.5, 0.27, title, size=11.4, color=K.NAVY, bold=True)
    K.text(s, 7.85, iy + 0.28, 4.5, 0.48, desc, size=9.8, color=K.SLATE, line_spacing=1.06)
    iy += 0.76

K.round_rect(s, 7.25, 5.55, 5.17, 0.72, fill=K.BLUE_SOFT, line=K.BLUE_LINE, radius=0.1)
K.text(s, 7.42, 5.65, 4.84, 0.54, [
    {"runs": [{"text": "Why? ", "bold": True, "color": K.BLUE_DARK},
              {"text": "“(Reuters)” can leak the label. Cleaning makes the task fairer — and harder.", "color": K.NAVY}]}
], size=10.0, line_spacing=1.04, anchor="middle")

K.text(s, 0.65, 6.6, 12.0, 0.24,
       "Only python app.py --demo uses synthetic data; it is never used for any reported result.",
       size=8.7, color=K.MUTED)
K.notes(s, """[~50 sec] The data is real ISOT: Fake.csv has 23,481 articles and True.csv has 21,417, for 44,898 raw rows. After cleaning we keep 38,586: 17,392 fake and 21,194 real. Cleaning is part of the contribution because raw ISOT has shortcuts: HTML and URLs, Reuters datelines, and repeated source boilerplate. A model could learn '(Reuters)' instead of learning news style. We strip those artifacts, remove duplicates and very short rows, and keep case and punctuation in content_clean. So the task is fairer and harder. The synthetic demo mode exists only as a smoke test and is never used in reported numbers.""")


# ===========================================================================
# 06 — EVALUATION PROTOCOL
# ===========================================================================
s = new_slide()
K.header(s, "EVALUATION DESIGN", "Two protocols, kept deliberately separate", 6, TOTAL)

# Paper protocol card
K.round_rect(s, 0.65, 1.55, 5.91, 3.48, fill=K.WHITE, line=K.BLUE_LINE, radius=0.055)
K.pill(s, 0.92, 1.8, 2.82, 0.3, "PAPER PROTOCOL · THE COMPARISON", fill=K.BLUE_SOFT, color=K.BLUE_DARK, line=K.BLUE_LINE, size=8.0, spacing=50)
K.text(s, 0.92, 2.22, 5.25, 0.4, "Stratified 60 / 20 / 20", size=20, color=K.NAVY, bold=True)
K.text(s, 0.92, 2.65, 5.2, 0.24, "Random stratified split  ·  seed 42", size=10.0, color=K.MUTED)

bw, by, bh = 5.37, 3.03, 0.58
w1, w2 = bw * 0.60, bw * 0.20
K.rect(s, 0.92, by, w1 - 0.025, bh, fill=K.BLUE, line=None)
K.rect(s, 0.92 + w1 + 0.015, by, w2 - 0.02, bh, fill=K.PURPLE, line=None)
K.rect(s, 0.92 + w1 + w2 + 0.02, by, w2 - 0.02, bh, fill=K.GREEN, line=None)
for frac_label, cx, cw_seg in [("60%", 0.92, w1 - 0.025), ("20%", 0.92 + w1 + 0.015, w2 - 0.02), ("20%", 0.92 + w1 + w2 + 0.02, w2 - 0.02)]:
    K.text(s, cx, by + 0.14, cw_seg, 0.28, frac_label, size=10.5, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 0.92, 3.71, 5.35, 0.24, "Train 23,151   ·   Val 7,717   ·   Test 7,718", size=10.2, color=K.NAVY, bold=True)
for j, bullet in enumerate([
    "F1 is the primary metric; test fake ratio ≈ 45.1%",
    "Same rows and labels for baseline and improvement",
    "Used for replication, ablation and significance tests",
]):
    K.circle(s, 0.96, 4.15 + j * 0.29 + 0.065, 0.06, K.BLUE)
    K.text(s, 1.12, 4.11 + j * 0.29, 5.1, 0.25, bullet, size=9.7, color=K.SLATE)

# App protocol card
K.round_rect(s, 6.77, 1.55, 5.91, 3.48, fill=K.SOFT, line=K.LINE, radius=0.055)
K.pill(s, 7.04, 1.8, 2.34, 0.3, "APP / SERVING PROTOCOL", fill=K.PURPLE_SOFT, color=K.PURPLE, line=K.PURPLE_LINE, size=8.0, spacing=50)
K.text(s, 7.04, 2.22, 5.25, 0.4, "Chronological 70 / 15 / 15", size=20, color=K.NAVY, bold=True)
K.text(s, 7.04, 2.65, 5.2, 0.24, "Date-ordered  ·  title groups kept together", size=10.0, color=K.MUTED)

bw2, bx2 = 5.37, 7.04
u1, u2 = bw2 * 0.70, bw2 * 0.15
K.rect(s, bx2, by, u1 - 0.025, bh, fill=K.BLUE, line=None)
K.rect(s, bx2 + u1 + 0.015, by, u2 - 0.02, bh, fill=K.PURPLE, line=None)
K.rect(s, bx2 + u1 + u2 + 0.02, by, u2 - 0.02, bh, fill=K.GREEN, line=None)
for frac_label, cx, cw_seg in [("70%", bx2, u1 - 0.025), ("15%", bx2 + u1 + 0.015, u2 - 0.02), ("15%", bx2 + u1 + u2 + 0.02, u2 - 0.02)]:
    K.text(s, cx, by + 0.14, cw_seg, 0.28, frac_label, size=10.5, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 7.04, 3.71, 5.35, 0.24, "Train 27,051   ·   Val 5,802   ·   Test 5,733", size=10.2, color=K.NAVY, bold=True)
for j, bullet in enumerate([
    "Test fake ratio 11.3% — accuracy alone is misleading",
    "Report macro-F1, fake-class F1, MCC and confusion",
    "Used by the four models served in the Flask app",
]):
    K.circle(s, 7.08, 4.15 + j * 0.29 + 0.065, 0.06, K.PURPLE)
    K.text(s, 7.24, 4.11 + j * 0.29, 5.15, 0.25, bullet, size=9.7, color=K.SLATE)

# Discipline band
K.round_rect(s, 0.65, 5.25, 12.03, 1.34, fill=K.NAVY, line=None, radius=0.055)
K.text(s, 0.93, 5.4, 8.0, 0.2, "DISCIPLINE THAT MAKES THE RESULT CREDIBLE", size=8.4, color="7DD3FC", bold=True, spacing=115)
for i, (num, head, desc) in enumerate([
    ("01", "Tune on validation only", "C, threshold and calibration"),
    ("02", "Touch test once", "7,718 rows for the paper protocol"),
    ("03", "Compare like with like", "same rows, labels and metric"),
]):
    x = 0.93 + i * 4.0
    K.text(s, x, 5.69, 0.38, 0.28, num, size=12, color=K.GREEN_BRIGHT, bold=True)
    K.text(s, x + 0.43, 5.69, 3.4, 0.28, head, size=11.4, color=K.WHITE, bold=True)
    K.text(s, x + 0.43, 5.99, 3.4, 0.25, desc, size=9.5, color="94A3B8")
K.notes(s, """[~50 sec] We deliberately keep two protocols separate. The paper protocol is a stratified random 60/20/20 split with seed 42: 23,151 train, 7,717 validation and 7,718 test. That is the fair setting for replicating the paper and comparing our change, because baseline and improvement see exactly the same rows. The app protocol is chronological and title-grouped 70/15/15: 27,051 train, 5,802 validation, 5,733 test, with only 11.3 percent fake in the test set, so we report macro-F1, fake-class F1 and MCC rather than accuracy alone. In both protocols we tune on validation, touch test once, and compare like with like.""")


# ===========================================================================
# 07 — REPLICATION RESULTS
# ===========================================================================
s = new_slide()
K.header(s, "STEP 1  ·  REPLICATION", "We reproduced the paper's classical ISOT baselines", 7, TOTAL)

# Pipeline strip
flow = [
    ("Cleaned article", "title + text"),
    ("Word TF-IDF", "lower-case unigrams"),
    ("Paper classifiers", "Logistic Regression · Linear SVM · Naive Bayes"),
    ("Prediction", "Real (0) / Fake (1)"),
]
fxs = [0.65, 3.30, 6.65, 10.20]
fws = [2.40, 3.10, 3.30, 2.48]
for i, ((title, sub), fx, fw) in enumerate(zip(flow, fxs, fws)):
    K.round_rect(s, fx, 1.55, fw, 0.72, fill=K.SOFT, line=K.LINE, radius=0.11)
    K.text(s, fx + 0.12, 1.63, fw - 0.24, 0.25, title, size=10.3, color=K.NAVY, bold=True, align="c")
    K.text(s, fx + 0.08, 1.9, fw - 0.16, 0.25, sub, size=7.9 if i == 2 else 8.4, color=K.MUTED, align="c")
    if i < 3:
        K.arrow_shape(s, fx + fw + 0.02, 1.80, 0.2, 0.22, K.BLUE)

headers = ["Model  ·  seed 42", "Accuracy", "Precision", "Recall", "F1", "MCC"]
rows = [
    ["Paper LR  —  TF-IDF words", "0.9841", "0.9844", "0.9802", "0.9823", "0.9678"],
    ["Paper SVM  —  TF-IDF words", "0.9842", "0.9850", "0.9799", "0.9824", "0.9681"],
    ["Paper Naive Bayes  —  TF-IDF words", "0.9328", "0.9193", "0.9327", "0.9260", "0.8644"],
]
K.data_table(s, 0.65, 2.55, 8.02, headers, rows, col_ratios=[2.75, 1.0, 0.95, 0.9, 0.88, 0.95],
             row_h=0.64, header_h=0.43, body_size=11.0, header_size=9.0, highlight=1,
             highlight_fill=K.BLUE_SOFT, highlight_bar=K.BLUE)

# Setup card
K.round_rect(s, 8.95, 2.55, 3.73, 2.42, fill=K.SOFT, line=K.LINE, radius=0.07)
K.text(s, 9.18, 2.72, 3.3, 0.2, "TEST SETUP", size=8.3, color=K.BLUE, bold=True, spacing=105)
K.text(s, 9.18, 2.95, 2.0, 0.48, "7,718", size=26, color=K.NAVY, bold=True, line_spacing=0.9)
K.text(s, 11.02, 3.09, 1.5, 0.25, "held-out test\narticles", size=8.9, color=K.MUTED, line_spacing=1.05)
K.hline(s, 9.18, 3.62, 3.27, K.LINE, 0.009)
K.text(s, 9.18, 3.78, 3.28, 0.25, "Seed 42  ·  F1 primary metric", size=10.0, color=K.NAVY, bold=True)
K.text(s, 9.18, 4.12, 3.28, 0.25, "Stratified 60/20/20  ·  cleaned ISOT", size=9.7, color=K.SLATE)
K.text(s, 9.18, 4.47, 3.28, 0.35, "SVM row is the baseline for our comparison", size=8.8, color=K.BLUE_DARK, bold=True)

# Scope notes
K.round_rect(s, 0.65, 5.31, 8.02, 1.2, fill=K.WHITE, line=K.LINE, radius=0.08)
K.text(s, 0.9, 5.47, 7.5, 0.23, "What “replicated” means here", size=10.5, color=K.NAVY, bold=True)
K.text(s, 0.9, 5.75, 7.52, 0.6,
       "The paper's ISOT evaluation protocol and its three traditional baselines: Logistic Regression, Linear SVM and Naive Bayes with TF-IDF.",
       size=10.0, color=K.SLATE, line_spacing=1.08)
K.round_rect(s, 8.95, 5.31, 3.73, 1.2, fill=K.AMBER_SOFT, line=K.AMBER_LINE, radius=0.08)
K.text(s, 9.17, 5.45, 3.26, 0.23, "SCOPE NOTE", size=8.1, color=K.AMBER, bold=True, spacing=95)
K.text(s, 9.17, 5.68, 3.28, 0.7,
       "Not reproduced: the paper's CNN, BiLSTM, BERT or DeBERTa models, or its other 9 datasets.",
       size=9.1, color=K.INK, line_spacing=1.06)
K.notes(s, """[~45 sec] Step one is replication. We used the same cleaned ISOT rows and a stratified 60/20/20 split with seed 42, and trained the three classical baselines from the paper: TF-IDF with Logistic Regression, Linear SVM and Naive Bayes. On the 7,718 test articles, Logistic Regression reaches 0.9823 F1, Linear SVM 0.9824, and Naive Bayes 0.9260. Linear SVM is therefore our baseline for the improvement. The scope note matters: we replicated the traditional-ML ISOT experiment from the paper, not its deep neural or transformer models and not the other nine datasets.""")


# ===========================================================================
# 08 — THE OPPORTUNITY
# ===========================================================================
s = new_slide()
K.header(s, "OPPORTUNITY", "The baseline throws away information the paper values", 8, TOTAL)

# Left card
K.round_rect(s, 0.65, 1.55, 5.6, 3.6, fill=K.WHITE, line=K.LINE, radius=0.055)
K.text(s, 0.92, 1.74, 5.1, 0.3, "What default word TF-IDF does", size=13.5, color=K.NAVY, bold=True)
K.round_rect(s, 0.92, 2.16, 5.05, 0.72, fill=K.SOFT, line=K.LINE, radius=0.08)
K.text(s, 1.1, 2.27, 4.75, 0.24, "TfidfVectorizer()   # default settings", size=11.3, color=K.NAVY, bold=True, font=K.MONO)
K.text(s, 1.1, 2.55, 4.7, 0.23, "lowercase=True   →   whole-word tokens only", size=9.6, color=K.BLUE_DARK, font=K.MONO)

losses = [
    ("Capital letters lost", "\"Trump\" and \"trump\" collapse into one token"),
    ("Punctuation & emphasis lost", "!!!, ???, quotes and ellipses are discarded"),
    ("Sub-word form hidden", "government, governments, governmental split apart"),
]
ly = 3.08
for head, desc in losses:
    K.circle(s, 0.94, ly + 0.01, 0.34, K.ROSE_SOFT)
    K.text(s, 0.94, ly + 0.055, 0.34, 0.23, "×", size=13, color=K.ROSE, bold=True, align="c")
    K.text(s, 1.42, ly - 0.02, 4.55, 0.26, head, size=11.1, color=K.NAVY, bold=True)
    K.text(s, 1.42, ly + 0.235, 4.55, 0.25, desc, size=9.3, color=K.SLATE)
    ly += 0.61

# Right quote card
K.round_rect(s, 6.47, 1.55, 6.21, 3.6, fill=K.NAVY, line=None, radius=0.055)
K.text(s, 6.75, 1.76, 5.1, 0.22, "THE PAPER'S OWN SIGNAL", size=8.5, color="7DD3FC", bold=True, spacing=115)
K.text(s, 6.7, 1.97, 0.65, 0.75, "“", size=56, color=K.SKY, bold=True, line_spacing=0.8)
K.text(s, 6.76, 2.61, 5.62, 1.05, "Capitalization can be a relevant signal for fake news detection.",
       size=20.5, color=K.WHITE, bold=True, line_spacing=1.02)
K.text(s, 6.76, 3.92, 5.58, 0.94,
       "That is why the paper evaluates cased transformer models — yet its TF-IDF baselines still lower-case the text before training.",
       size=10.4, color="CBD5E1", line_spacing=1.11)

# Hypothesis band
K.round_rect(s, 0.65, 5.42, 12.03, 1.2, fill=K.GREEN_SOFT, line=K.GREEN_LINE, radius=0.08)
K.text(s, 0.92, 5.59, 6.0, 0.2, "OUR HYPOTHESIS", size=8.5, color=K.GREEN_DARK, bold=True, spacing=115)
K.text(s, 0.92, 5.83, 11.5, 0.48,
       "Preserve case and punctuation at the feature stage — without changing the classifier or the evaluation.",
       size=15.0, color=K.NAVY, bold=True)
K.notes(s, """[~40 sec] Here is the gap we noticed. Default TF-IDF sets lowercase=True and uses whole words. It discards capitals and punctuation, and it hides sub-word structure. Yet the paper itself treats capitalization as a potentially relevant fake-news signal in its cased transformer models. So our hypothesis is simple: keep case and punctuation at the feature-extraction stage, but keep the same linear classifier and the same evaluation. No new preprocessing tricks, no new model family, no test-set tuning.""")


# ===========================================================================
# 09 — THE ONE STRUCTURAL CHANGE
# ===========================================================================
s = new_slide()
K.header(s, "STEP 2  ·  OUR SINGLE STRUCTURAL CHANGE", "Replace lower-cased words with cased character n-grams", 9, TOTAL)

# Before / after cards
K.round_rect(s, 0.65, 1.55, 5.42, 1.7, fill=K.SOFT, line=K.LINE, radius=0.07)
K.text(s, 0.9, 1.72, 4.8, 0.2, "BASELINE  ·  PAPER STYLE", size=8.4, color=K.MUTED, bold=True, spacing=100)
K.text(s, 0.9, 2.02, 4.93, 0.4, "Article  →  Lower-cased word TF-IDF", size=13.1, color=K.NAVY, bold=True)
K.text(s, 0.9, 2.58, 4.93, 0.32, "default TfidfVectorizer()  ·  same Linear SVM family", size=9.4, color=K.SLATE)

K.circle(s, 6.275, 2.05, 0.66, K.BLUE)
K.text(s, 6.275, 2.19, 0.66, 0.3, "→", size=21, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 5.92, 2.82, 1.36, 0.24, "ONE CHANGE", size=8.0, color=K.BLUE_DARK, bold=True, align="c", spacing=80)

K.round_rect(s, 7.15, 1.55, 5.53, 1.7, fill=K.GREEN_SOFT, line=K.GREEN_LINE, radius=0.07)
K.text(s, 7.42, 1.72, 4.9, 0.2, "IMPROVED  ·  OURS", size=8.4, color=K.GREEN_DARK, bold=True, spacing=100)
K.text(s, 7.42, 2.02, 5.0, 0.4, "Article  →  Cased character TF-IDF", size=13.1, color=K.NAVY, bold=True)
K.text(s, 7.42, 2.58, 5.0, 0.32, "3–5 character n-grams  ·  same Linear SVM family", size=9.4, color=K.SLATE)

# Code block
K.round_rect(s, 0.65, 3.52, 7.15, 2.68, fill=K.NAVY, line=None, radius=0.055)
K.text(s, 0.94, 3.69, 5.0, 0.2, "THE NEW FEATURE VIEW", size=8.3, color="7DD3FC", bold=True, spacing=110)
code_paras = [
    [{"text": "TfidfVectorizer(", "color": "E2E8F0"}],
    [{"text": "    analyzer=", "color": "E2E8F0"}, {"text": "\"char_wb\"", "color": "86EFAC"}, {"text": ",", "color": "E2E8F0"}],
    [{"text": "    ngram_range=", "color": "E2E8F0"}, {"text": "(3, 5)", "color": "93C5FD"}, {"text": ",", "color": "E2E8F0"}],
    [{"text": "    lowercase=", "color": "E2E8F0"}, {"text": "False", "color": "FBBF24"}, {"text": ",", "color": "E2E8F0"}, {"text": "        # keep case", "color": "94A3B8"}],
    [{"text": "    min_df=", "color": "E2E8F0"}, {"text": "3", "color": "93C5FD"}, {"text": ",", "color": "E2E8F0"}],
    [{"text": "    max_features=", "color": "E2E8F0"}, {"text": "200_000", "color": "93C5FD"}, {"text": ",", "color": "E2E8F0"}],
    [{"text": "    sublinear_tf=", "color": "E2E8F0"}, {"text": "True", "color": "FBBF24"}, {"text": ",", "color": "E2E8F0"}],
    [{"text": ")", "color": "E2E8F0"}],
]
K.text(s, 0.94, 3.98, 6.55, 2.05, [{"runs": paras, "font": K.MONO, "size": 11.6, "line_spacing": 1.13} for paras in code_paras],
       size=11.6, font=K.MONO, color="E2E8F0", line_spacing=1.12)

# Right explanation card
K.round_rect(s, 8.02, 3.52, 4.66, 2.68, fill=K.WHITE, line=K.LINE, radius=0.055)
K.text(s, 8.28, 3.72, 4.1, 0.28, "What changes in practice", size=12.4, color=K.NAVY, bold=True)
items = [
    ("char_wb", "character pieces inside word boundaries"),
    ("3–5 grams", "capitals, punctuation, affixes and typos"),
    ("lowercase=False", "keeps case and punctuation visible"),
    ("validation only", "C chosen on validation; test evaluated once"),
]
iy = 4.12
for lead, desc in items:
    K.rect(s, 8.28, iy + 0.09, 0.055, 0.22, fill=K.GREEN, line=None)
    K.text(s, 8.45, iy, 4.0, 0.56, [
        {"runs": [{"text": lead, "bold": True, "color": K.GREEN_DARK, "font": K.MONO, "size": 9.6},
                  {"text": "  " + desc, "color": K.SLATE}], "size": 9.4}
    ], size=9.4, color=K.SLATE, line_spacing=1.05)
    iy += 0.49

K.text(s, 0.65, 6.42, 12.03, 0.3,
       "Only the TF-IDF feature view changes — every other part of the experimental setup stays fixed.",
       size=11.2, color=K.BLUE_DARK, bold=True, align="c")
K.notes(s, """[~50 sec] This is our single structural change. Instead of lower-cased word TF-IDF, we use cased character n-gram TF-IDF: analyzer char_wb, 3 to 5 character pieces within word boundaries, lowercase=False, min_df=3, at most 200,000 features, and sublinear TF. We keep the same Linear SVM family, the same rows and labels, the same split and the same F1 metric. Capital letters, punctuation, suffixes and typos now remain visible to the feature extractor. C is selected on validation only, and the test set is evaluated once.""")


# ===========================================================================
# 10 — HEAD-TO-HEAD RESULTS
# ===========================================================================
s = new_slide()
K.header(s, "RESULTS  ·  SAME TEST SET (7,718 ARTICLES, SEED 42)", "A large, consistent gain on the paper's protocol", 10, TOTAL)

# Dark KPI panel
K.round_rect(s, 0.65, 1.55, 4.35, 4.95, fill=K.NAVY, line=None, radius=0.055)
K.text(s, 0.95, 1.78, 3.5, 0.2, "TEST F1", size=8.9, color="93C5FD", bold=True, spacing=120)
K.text(s, 0.92, 2.0, 3.8, 0.9, "0.9981", size=48, color=K.GREEN_BRIGHT, bold=True, line_spacing=0.92)
K.text(s, 0.95, 2.9, 3.5, 0.3, "baseline  0.9824", size=12.5, color="CBD5E1")
K.pill(s, 0.95, 3.27, 1.56, 0.36, "+ 0.0157 F1", fill="064E3B", color="A7F3D0", size=9.3, spacing=35)
K.hline(s, 0.95, 3.92, 3.75, K.NAVY_LINE, 0.009)
K.text(s, 0.95, 4.1, 3.5, 0.2, "TEST ERRORS", size=8.9, color="93C5FD", bold=True, spacing=120)
K.text(s, 0.92, 4.3, 1.35, 0.78, "13", size=45, color=K.WHITE, bold=True, line_spacing=0.92)
K.text(s, 2.08, 4.47, 2.0, 0.26, "vs 122 baseline", size=10.8, color="CBD5E1")
K.pill(s, 2.08, 4.82, 1.62, 0.33, "−89% errors", fill="064E3B", color="A7F3D0", size=9.0, spacing=25)
K.text(s, 0.95, 5.72, 3.8, 0.58, "Accuracy 0.9842 → 0.9983\nChronological test set is separate (slide 13)", size=9.2, color="94A3B8", line_spacing=1.2)

# Right metric table card
K.round_rect(s, 5.25, 1.55, 7.43, 4.95, fill=K.WHITE, line=K.LINE, radius=0.055)
K.text(s, 5.52, 1.74, 6.8, 0.3, "Metric-by-metric comparison", size=13.4, color=K.NAVY, bold=True)
K.text(s, 5.52, 2.04, 6.8, 0.24, "Paper-style TF-IDF + SVM   vs   our cased char TF-IDF + SVM", size=9.4, color=K.MUTED)

headers = ["Metric", "Paper SVM", "Ours", "Change"]
rows = [
    ["Accuracy", "0.9842", "0.9983", "+ 0.0141"],
    ["Precision", "0.9850", "0.9988", "+ 0.0138"],
    ["Recall", "0.9799", "0.9974", "+ 0.0175"],
    ["F1 score", "0.9824", "0.9981", "+ 0.0157"],
    ["MCC", "0.9681", "0.9966", "+ 0.0285"],
]
K.data_table(s, 5.52, 2.45, 6.9, headers, rows, col_ratios=[1.45, 1.05, 1.0, 1.0],
             row_h=0.48, header_h=0.4, body_size=11.2, header_size=9.0, highlight=3,
             highlight_fill=K.GREEN_SOFT, highlight_bar=K.GREEN)
K.round_rect(s, 5.52, 5.42, 6.9, 0.82, fill=K.GREEN_SOFT, line=K.GREEN_LINE, radius=0.08)
K.text(s, 5.75, 5.55, 6.45, 0.26, [
    {"runs": [{"text": "Errors fall 122 → 13", "bold": True, "color": K.GREEN_DARK},
              {"text": "  —  89% fewer mistakes on the identical 7,718 test rows.", "color": K.NAVY}]}
], size=10.7)
K.text(s, 5.75, 5.85, 6.4, 0.24, "No test-set tuning: C and the feature view were selected using validation only.",
       size=9.0, color=K.SLATE)
K.notes(s, """[~45 sec] Here is the head-to-head result on the identical 7,718-row test set, seed 42. Paper-style TF-IDF with Linear SVM reaches 0.9824 F1 with 122 errors. Our cased character TF-IDF with the same Linear SVM family reaches 0.9981 F1 with 13 errors. That is an F1 gain of 0.0157 and an 89 percent reduction in errors. Accuracy, precision, recall and MCC all improve too. Notice we say 'same classifier family', because C is tuned on validation for the new feature space, exactly as the protocol requires.""")


# ===========================================================================
# 11 — WHY IT WORKS
# ===========================================================================
s = new_slide()
K.header(s, "INTERPRETATION", "Why character n-grams help — and why it is still one change", 11, TOTAL)

grid = [
    ("Aa", "Capitalization", "\"Trump\" vs \"trump\"; \"US\" vs \"us\" now carry different features.", K.BLUE, K.BLUE_SOFT, 25, K.FONT),
    ("!!!", "Punctuation & emphasis", "Exclamations, question marks, quotes and ellipses survive tokenization.", K.PURPLE, K.PURPLE_SOFT, 21, K.FONT),
    ("ing", "Morphology & variants", "government, governments and governmental share character pieces.", K.GREEN, K.GREEN_SOFT, 22, K.MONO),
    ("typo", "Typos & formatting", "Irregular spelling and layout patterns become visible to the model.", K.AMBER, K.AMBER_SOFT, 19, K.MONO),
]
for i, (icon, title, desc, accent, soft, isize, ifont) in enumerate(grid):
    col, row = i % 2, i // 2
    gx = 0.65 + col * (3.41 + 0.18)
    gy = 1.55 + row * (1.62 + 0.17)
    K.round_rect(s, gx, gy, 3.41, 1.62, fill=K.WHITE, line=K.LINE, radius=0.07)
    K.round_rect(s, gx + 0.22, gy + 0.22, 0.78, 0.58, fill=soft, line=None, radius=0.16)
    K.text(s, gx + 0.22, gy + 0.33, 0.78, 0.36, icon, size=isize, color=accent, bold=True, font=ifont, align="c", anchor="middle")
    K.text(s, gx + 1.14, gy + 0.29, 2.08, 0.34, title, size=11.7, color=K.NAVY, bold=True)
    K.text(s, gx + 0.24, gy + 0.95, 2.96, 0.55, desc, size=9.5, color=K.SLATE, line_spacing=1.07)

K.round_rect(s, 7.86, 1.55, 4.82, 3.41, fill=K.NAVY, line=None, radius=0.055)
K.text(s, 8.13, 1.73, 4.3, 0.2, "WHY THIS IS A STRUCTURAL CHANGE", size=8.2, color="7DD3FC", bold=True, spacing=95)
struct = [
    ("01", "One stage replaced", "TF-IDF feature extraction only — not extra features or models."),
    ("02", "Same model family", "Linear SVM; same rows, labels, split, metric and validation rule."),
    ("03", "Validation-only selection", "Feature view fixed before the test set is ever evaluated."),
]
sy = 2.08
for num, head, desc in struct:
    K.text(s, 8.13, sy + 0.01, 0.38, 0.24, num, size=10.5, color=K.GREEN_BRIGHT, bold=True)
    K.text(s, 8.6, sy - 0.01, 3.82, 0.26, head, size=11.2, color=K.WHITE, bold=True)
    K.text(s, 8.6, sy + 0.27, 3.82, 0.42, desc, size=9.2, color="CBD5E1", line_spacing=1.05)
    sy += 0.82

K.round_rect(s, 0.65, 5.22, 12.03, 1.18, fill=K.SOFT, line=K.LINE, radius=0.06)
K.text(s, 0.92, 5.38, 5.0, 0.2, "WHAT IT IS NOT", size=8.4, color=K.BLUE, bold=True, spacing=110)
K.text(s, 0.92, 5.64, 11.45, 0.6, [
    {"runs": [{"text": "Not a stack of hand-crafted features, not a new classifier, and not test-set tuning. The gain comes from ", "color": K.SLATE},
              {"text": "one principled feature-view change.", "bold": True, "color": K.NAVY}]}
], size=12.6, line_spacing=1.05)
K.notes(s, """[~40 sec] Why should this help? Character n-grams see things word TF-IDF cannot: capitalization patterns like Trump versus trump, punctuation and emphasis, shared sub-word pieces across related words, and irregular spelling or formatting. These are stylistic cues, and the paper itself treats capitalization as a signal. But it remains one clean structural change: we replace only the TF-IDF feature extraction stage. The classifier family, data, split, metric and validation discipline all stay the same. It is not a bundle of hand-crafted features.""")


# ===========================================================================
# 12 — SIGNIFICANCE & STABILITY
# ===========================================================================
s = new_slide()
K.header(s, "ROBUSTNESS & SIGNIFICANCE", "The gain is large, significant and stable", 12, TOTAL)

stats_cards = [
    ("EXACT McNEMAR TEST", "p = 9.245 × 10⁻²⁹", "Only baseline correct: 4   ·   only ours correct: 113", K.BLUE),
    ("95% BOOTSTRAP CI FOR F1 GAIN", "[+0.01272, +0.01885]", "The entire interval lies above zero", K.PURPLE),
    ("5-SEED MEAN TEST F1 (SEEDS 42–46)", "0.9817 → 0.9985", "±0.0018 → ±0.0006  ·  per-seed errors: 13, 16, 6, 8, 10", K.GREEN),
]
for i, (label, value, cap, accent) in enumerate(stats_cards):
    cy = 1.55 + i * 1.66
    K.round_rect(s, 0.65, cy, 5.05, 1.5, fill=K.WHITE, line=K.LINE, radius=0.07)
    K.rect(s, 0.65, cy + 0.18, 0.055, 1.14, fill=accent, line=None)
    K.text(s, 0.92, cy + 0.16, 4.5, 0.2, label, size=8.2, color=K.MUTED, bold=True, spacing=80)
    K.text(s, 0.9, cy + 0.42, 4.6, 0.46, value, size=21.0 if i != 1 else 20.0, color=K.NAVY, bold=True)
    K.text(s, 0.92, cy + 1.0, 4.55, 0.3, cap, size=9.2, color=K.SLATE)

K.round_rect(s, 5.95, 1.55, 6.73, 4.95, fill=K.WHITE, line=K.LINE, radius=0.055)
K.text(s, 6.2, 1.72, 6.2, 0.28, "Ablation on the same split", size=12.6, color=K.NAVY, bold=True)
K.text(s, 6.2, 2.0, 6.2, 0.22, "Mean test F1 ± std over 5 seeds  ·  everything fixed except the feature view", size=8.8, color=K.MUTED)
K.image_fit(s, CHART, 6.12, 2.27, 6.4, 3.4)
K.text(s, 6.2, 5.86, 6.22, 0.42,
       "Final model is also best on seed-42 validation (macro-F1 0.9983). Selection never uses test.",
       size=8.8, color=K.SLATE, align="c", line_spacing=1.08)
K.notes(s, """[~50 sec] Is the improvement real, or one lucky split? Three checks. First, an exact McNemar test on the paired predictions: only four rows were correct by the baseline and wrong by ours, while 113 were wrong by the baseline and correct by ours. That gives p about 9.245 times 10 to the minus 29. Second, a 95 percent bootstrap confidence interval for the F1 gain is plus 0.01272 to plus 0.01885, entirely above zero. Third, we repeated the split over five seeds: mean F1 is 0.9817 plus or minus 0.0018 for the paper baseline, versus 0.9985 plus or minus 0.0006 for our final model. The chart also shows cased word TF-IDF and cased words plus style features, both below the final character model.""")


# ===========================================================================
# 13 — DEPLOYMENT
# ===========================================================================
s = new_slide()
K.header(s, "STEP 3  ·  DEPLOYMENT", "Shipped as a working NLP2 web application", 13, TOTAL)

# Flow band
K.round_rect(s, 0.65, 1.55, 12.03, 1.08, fill=K.NAVY, line=None, radius=0.06)
flow_items = [
    ("01  INPUT", "Title + article"),
    ("02  PIPELINE", "Clean → features"),
    ("03  MODELS", "4 calibrated predictors"),
    ("04  USER SEES", "Verdict + similar news + chat assistant"),
]
for i, (lab, val) in enumerate(flow_items):
    fx = 0.94 + i * 2.96
    K.text(s, fx, 1.71, 2.58, 0.2, lab, size=8.0, color="7DD3FC", bold=True, spacing=95)
    K.text(s, fx, 1.96, 2.55, 0.5, val, size=11.0, color=K.WHITE, bold=True, line_spacing=1.02)
    if i < 3:
        K.text(s, fx + 2.58, 1.97, 0.34, 0.3, "›", size=18, color=K.GREEN_BRIGHT, bold=True, align="c", anchor="middle")

# Left table
K.round_rect(s, 0.65, 2.9, 7.05, 3.55, fill=K.WHITE, line=K.LINE, radius=0.055)
K.text(s, 0.9, 3.08, 6.55, 0.28, "Four models served  ·  chronological 70/15/15 test set (5,733 rows)",
       size=12.1, color=K.NAVY, bold=True)
headers = ["Model", "Accuracy", "Macro-F1", "Fake-class F1"]
rows = [
    ["TF-IDF + Logistic Regression", "0.9918", "0.9795", "0.9637"],
    ["LSTM", "0.9838", "0.9596", "0.9284"],
    ["SBERT + SVM", "0.9707", "0.9269", "0.8704"],
    ["Cased char TF-IDF + SVM  (primary)", "0.9984", "0.9961", "0.9930"],
]
K.data_table(s, 0.9, 3.52, 6.55, headers, rows, col_ratios=[2.55, 0.92, 0.95, 0.95],
             row_h=0.45, header_h=0.4, body_size=10.2, header_size=8.8, highlight=3,
             highlight_fill=K.GREEN_SOFT, highlight_bar=K.GREEN)
K.text(s, 0.9, 5.86, 6.55, 0.42,
       "Primary model chosen by validation macro-F1. The UI shows calibrated probabilities, thresholds and a warning when models disagree.",
       size=8.7, color=K.SLATE, line_spacing=1.08)

# Right primary card
K.round_rect(s, 7.9, 2.9, 4.78, 3.55, fill=K.GREEN_SOFT, line=K.GREEN_LINE, radius=0.055)
K.pill(s, 8.14, 3.1, 1.36, 0.29, "PRIMARY MODEL", fill=K.WHITE, color=K.GREEN_DARK, line=K.GREEN_LINE, size=7.7, spacing=45)
K.text(s, 8.1, 3.44, 1.3, 0.82, "9", size=49, color=K.GREEN_DARK, bold=True, line_spacing=0.9)
K.text(s, 9.18, 3.55, 3.1, 0.3, "errors", size=18, color=K.NAVY, bold=True)
K.text(s, 9.18, 3.88, 3.1, 0.26, "out of 5,733 test articles", size=10.0, color=K.SLATE)

mini_stats = [
    ("ACCURACY", "0.9984"), ("MACRO-F1", "0.9961"),
    ("MCC", "0.9922"), ("THRESHOLD", "0.47"),
]
for i, (lab, val) in enumerate(mini_stats):
    col, row = i % 2, i // 2
    mx = 8.14 + col * 2.16
    my = 4.35 + row * 0.67
    K.text(s, mx, my, 1.95, 0.18, lab, size=7.7, color=K.MUTED, bold=True, spacing=75)
    K.text(s, mx, my + 0.2, 1.95, 0.32, val, size=13.2, color=K.NAVY, bold=True)

K.text(s, 8.14, 5.81, 4.3, 0.52,
       "Confusion: 5,083 TN · 2 FP · 7 FN · 641 TP.\nCalibrated Linear SVM · C=4 · balanced class weights.",
       size=8.5, color=K.SLATE, line_spacing=1.15)

K.text(s, 0.65, 6.62, 12.03, 0.28,
       "python app.py   →   http://127.0.0.1:5057     ·     83 automated tests passing     ·     calibrated verdicts + model-disagreement warning",
       size=9.3, color=K.MUTED, align="c")
K.notes(s, """[~45 sec] The research model is not left in a notebook. The Flask app serves four models: TF-IDF with Logistic Regression, an LSTM, SBERT with SVM, and our improved cased character TF-IDF with SVM. The improved model is the primary model by validation macro-F1. On the app's chronological 70/15/15 test set, it gets 0.9984 accuracy, 0.9961 macro-F1 and only 9 errors out of 5,733 rows. The app returns calibrated probabilities, shows thresholds, warns when models disagree, and adds content-based similar news. A chat panel at the top of the main field is always visible and ready. It answers project questions in English or Arabic using rules, TF-IDF FAQ retrieval and a session frame, and can explain your latest analysis. The round button at the bottom-right is a shortcut that scrolls back to it. It also states clearly that the output is a style signal, not a fact-check.""")


# ===========================================================================
# 14 — COURSE ALIGNMENT
# ===========================================================================
s = new_slide()
K.header(s, "COURSE ALIGNMENT  ·  NLP2 DS411", "Every available lecture is represented", 14, TOTAL)

course_cards = [
    ("Ch. 1  ·  Lectures 1–2", "Text Classification", "CORE", K.BLUE, K.BLUE_SOFT, K.BLUE_LINE,
     "Paper baselines, LSTM, precision/recall/F1 and validation-only tuning.", "simple_paper_demo.py  ·  notebook 05"),
    ("Ch. 2  ·  Lecture 3", "Recommender Systems", "CORE + DEMO", K.PURPLE, K.PURPLE_SOFT, K.PURPLE_LINE,
     "Content-based similar news in the app; toy collaborative filtering in Demo 1.", "src/recommender.py  ·  lesson_demos/01"),
    ("Ch. 3  ·  Lecture 4", "Information Retrieval", "DEMO", K.SKY, K.SKY_SOFT, K.SKY_LINE,
     "Inverted index and Boolean AND over 2,000 real cleaned ISOT articles.", "lesson_demos/01  ·  839 docs: trump AND president"),
    ("Ch. 4  ·  Lectures 5–6", "Ranked IR", "CORE + DEMO", K.GREEN, K.GREEN_SOFT, K.GREEN_LINE,
     "TF-IDF weighting, vector-space cosine and ranked retrieval.", "lesson_demos/01  ·  TF-IDF cosine ranking"),
    ("Ch. 5  ·  Lecture 8", "Encoder–Decoder", "DEMO", K.AMBER, K.AMBER_SOFT, K.AMBER_LINE,
     "GRU encoder–decoder toy model reverses 3 digits with 92% exact match.", "lesson_demos/03  ·  23/25 test exact match"),
    ("Ch. 6  ·  Lecture 7", "Chatbots & Dialogue", "CORE + DEMO", K.ROSE, K.ROSE_SOFT, K.ROSE_LINE,
     "In-app chat panel in the main field: rules, TF-IDF FAQ retrieval (EN/AR) and session frame.", "src/chatbot.py  ·  /api/chat  ·  lesson_demos/02"),
]
card_w = (12.03 - 2 * 0.18) / 3
for i, (chapter, title, badge, accent, soft, line, desc, evidence) in enumerate(course_cards):
    col, row = i % 3, i // 3
    cx = 0.65 + col * (card_w + 0.18)
    cy = 1.55 + row * (2.1 + 0.17)
    K.round_rect(s, cx, cy, card_w, 2.1, fill=K.WHITE, line=K.LINE, radius=0.06)
    K.text(s, cx + 0.24, cy + 0.2, 2.45, 0.22, chapter, size=8.2, color=accent, bold=True, spacing=70)
    bw = 0.78 if badge == "DEMO" else (0.88 if badge == "CORE" else 1.42)
    K.pill(s, cx + card_w - bw - 0.22, cy + 0.17, bw, 0.28, badge, fill=soft, color=accent, line=line, size=7.4, spacing=25)
    K.text(s, cx + 0.24, cy + 0.5, card_w - 0.45, 0.34, title, size=14.2, color=K.NAVY, bold=True)
    K.text(s, cx + 0.24, cy + 0.92, card_w - 0.45, 0.58, desc, size=9.5, color=K.SLATE, line_spacing=1.07)
    K.text(s, cx + 0.24, cy + 1.62, card_w - 0.45, 0.24, evidence, size=8.2, color=accent, bold=True)
    K.hline(s, cx + 0.24, cy + 1.52, card_w - 0.48, K.LINE, 0.008)

K.round_rect(s, 0.65, 6.17, 12.03, 0.58, fill=K.BLUE_SOFT, line=K.BLUE_LINE, radius=0.09)
K.text(s, 0.9, 6.28, 11.55, 0.36,
       "Standalone scripts (150–225 lines) live in lesson_demos/; the app's chat assistant lives in src/chatbot.py + /api/chat — results unchanged.",
       size=9.8, color=K.NAVY, align="c", anchor="middle")
K.notes(s, """[~40 sec] The project also maps onto every lecture PDF available on the platform. Chapters 1 and 4 are core because classification, TF-IDF and evaluation run through the project. Chapter 2 appears in the app's content-based similar-news recommender. Chapter 6 is now also in the app: a chat panel at the top of the main field (with a round shortcut button at the bottom-right) calls /api/chat, backed by src/chatbot.py with rules, TF-IDF FAQ retrieval in English and Arabic, a session frame for follow-ups like tell me more or why, and the latest analysis as context. Chapters 3, 5 and the standalone version of chapter 6 are demonstrated in three small scripts in lesson_demos: an inverted index with Boolean AND and ranking on 2,000 real articles; a GRU encoder–decoder with 92 percent exact match on a toy reversal task; and a nine-question FAQ chatbot demo. Chapters 7 to 9 were not present in the available lecture files.""")


# ===========================================================================
# 15 — TEAM & OWNERSHIP
# ===========================================================================
s = new_slide()
K.header(s, "TEAM & OWNERSHIP", "Seven people, matching the class poll", 15, TOTAL)

team = [
    ("PREPROCESSING  ·  1 VOTE", "Person 1", K.BLUE, K.BLUE_SOFT,
     ["Cleaning + leakage audit", "Chronological, title-grouped split", "Notebook 01"]),
    ("EMBEDDING  ·  1 VOTE", "Person 2", K.PURPLE, K.PURPLE_SOFT,
     ["Word2Vec / GloVe / SBERT study", "TF-IDF + LSTM text encoding", "Calibrated SBERT + SVM"]),
    ("RNN MODEL  ·  2 VOTES", "Persons 3 & 4", K.SKY, K.SKY_SOFT,
     ["Simple + stacked RNN", "BiRNN checkpoint retained", "Notebook 03"]),
    ("LSTM MODEL  ·  2 VOTES", "Persons 5 & 6", K.GREEN, K.GREEN_SOFT,
     ["P5: calibrated LSTM", "P6: 2026 paper + improvement", "P6: significance + 5 seeds"]),
    ("DEPLOYMENT  ·  1 VOTE", "Person 7", K.AMBER, K.AMBER_SOFT,
     ["Flask API + single-page UI", "Similar news + chat assistant", "83 automated tests"]),
]
tw = (12.03 - 4 * 0.14) / 5
for i, (role, person, accent, soft, items) in enumerate(team):
    tx = 0.65 + i * (tw + 0.14)
    K.round_rect(s, tx, 1.55, tw, 3.62, fill=K.WHITE, line=K.LINE, radius=0.065)
    K.rect(s, tx + 0.2, 1.7, 0.38, 0.055, fill=accent, line=None)
    K.text(s, tx + 0.2, 1.83, tw - 0.4, 0.4, role, size=7.6, color=accent, bold=True, spacing=45, line_spacing=1.0)
    K.text(s, tx + 0.2, 2.33, tw - 0.35, 0.35, person, size=15.2, color=K.NAVY, bold=True)
    K.hline(s, tx + 0.2, 2.83, tw - 0.4, K.LINE, 0.009)
    by = 2.99
    for item in items:
        K.circle(s, tx + 0.21, by + 0.065, 0.065, accent)
        K.text(s, tx + 0.37, by - 0.015, tw - 0.56, 0.62, item, size=8.9, color=K.SLATE, line_spacing=1.04)
        by += 0.68

K.round_rect(s, 0.65, 5.42, 12.03, 1.15, fill=K.NAVY, line=None, radius=0.06)
K.text(s, 0.93, 5.57, 8.5, 0.2, "BONUS WORK STAYED INSIDE THE VOTED ROLE SPLIT", size=8.2, color="7DD3FC", bold=True, spacing=85)
K.text(s, 0.93, 5.81, 8.1, 0.6,
       "Person 6 owns the 2026 paper, the one structural improvement and the statistical validation inside the LSTM / evaluation block.",
       size=10.9, color=K.WHITE, line_spacing=1.07)
K.text(s, 9.35, 5.68, 3.1, 0.18, "PRESENTATION FLOW", size=7.6, color="7DD3FC", bold=True, spacing=85)
K.text(s, 9.35, 5.91, 3.1, 0.34, "1  →  2  →  3–4  →  5  →  6  →  7", size=11.2, color=K.GREEN_BRIGHT, bold=True)
K.notes(s, """[~25 sec] Our seven-person split follows the class poll exactly: one person on preprocessing, one on embeddings, two on RNN models, two on LSTM models and one on deployment. The bonus work — the 2026 paper, the improvement and the statistical tests — sits with Person 6 inside the LSTM and evaluation block, so the poll structure does not change. Presentation order follows the pipeline: Person 1, Person 2, Persons 3 and 4, Person 5, Person 6, Person 7.""")


# ===========================================================================
# 16 — SCOPE & LIMITS
# ===========================================================================
s = new_slide()
K.header(s, "SCOPE & RESPONSIBLE INTERPRETATION", "What we can — and cannot — claim", 16, TOTAL)

# Supported claims
K.round_rect(s, 0.65, 1.55, 5.925, 4.46, fill=K.GREEN_SOFT, line=K.GREEN_LINE, radius=0.055)
K.circle(s, 0.92, 1.79, 0.4, K.GREEN)
K.text(s, 0.92, 1.86, 0.4, 0.25, "✓", size=13, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 1.46, 1.82, 4.8, 0.32, "What the evidence supports", size=13.4, color=K.NAVY, bold=True)

supported = [
    ("Replication", "The paper's classical ISOT pipeline — LR, Linear SVM and Naive Bayes under stratified 60/20/20."),
    ("One structural change", "Cased character 3–5-gram TF-IDF with the same Linear SVM family."),
    ("Performance + significance", "F1 0.9824 → 0.9981; errors 122 → 13; McNemar p ≈ 9.2 × 10⁻²⁹; 5-seed mean 0.9817 → 0.9985."),
    ("Working product", "Flask app serving 4 models (calibrated probabilities, disagreement warning, similar news, offline chat assistant) and 83 passing tests."),
]
uy = 2.42
for head, desc in supported:
    K.circle(s, 0.97, uy + 0.11, 0.07, K.GREEN)
    K.text(s, 1.18, uy - 0.02, 5.1, 0.26, head, size=10.8, color=K.NAVY, bold=True)
    K.text(s, 1.18, uy + 0.25, 5.12, 0.5, desc, size=9.4, color=K.SLATE, line_spacing=1.05)
    uy += 0.86

# Not claimed
K.round_rect(s, 6.755, 1.55, 5.925, 4.46, fill=K.ROSE_SOFT, line=K.ROSE_LINE, radius=0.055)
K.circle(s, 7.03, 1.79, 0.4, K.ROSE)
K.text(s, 7.03, 1.86, 0.4, 0.25, "×", size=13, color=K.WHITE, bold=True, align="c", anchor="middle")
K.text(s, 7.57, 1.82, 4.8, 0.32, "What we do not claim", size=13.4, color=K.NAVY, bold=True)

not_claimed = [
    ("General fact-checking", "ISOT scores reflect in-domain style and source signals — not truth verification."),
    ("Direct comparison with the paper's table", "Our dataset is leakage-cleaned, so absolute scores are not comparable to the raw-ISOT table."),
    ("Full paper replication", "Not reproduced: the paper's CNN, BiLSTM, BERT or DeBERTa models, and its other 9 datasets."),
    ("Cross-dataset generalisation", "No external-dataset test; the paper itself shows F1 can fall to roughly 0.50."),
]
ny = 2.42
for head, desc in not_claimed:
    K.circle(s, 7.08, ny + 0.11, 0.07, K.ROSE)
    K.text(s, 7.29, ny - 0.02, 5.08, 0.26, head, size=10.8, color=K.NAVY, bold=True)
    K.text(s, 7.29, ny + 0.25, 5.1, 0.5, desc, size=9.4, color=K.SLATE, line_spacing=1.05)
    ny += 0.86

K.round_rect(s, 0.65, 6.18, 12.03, 0.68, fill=K.NAVY, line=None, radius=0.08)
K.text(s, 0.92, 6.27, 11.5, 0.5,
       "The app itself says “style signal, not a fact-check” — and reports calibrated probabilities, not overconfident single scores.",
       size=10.9, color=K.WHITE, align="c", anchor="middle")
K.notes(s, """[~45 sec] A strong result needs clear limits. What we support: replication of the paper's classical ISOT pipeline, one structural change, a large significant and stable gain, and a working product. What we do not claim: this is not general fact-checking; our cleaned dataset means absolute numbers are not directly comparable to the paper's raw-ISOT table; we did not reproduce the paper's neural and transformer models or nine other datasets; and we did not run a cross-dataset test, where the paper shows F1 can fall to around 0.50. The app itself displays 'style signal, not a fact-check' and shows calibrated probabilities.""")


# ===========================================================================
# 17 — CLOSING / Q&A
# ===========================================================================
s = new_slide(K.NAVY)
K.circle(s, 10.55, -1.0, 4.7, K.NAVY_CARD)
K.circle(s, 11.28, -0.27, 3.25, None, K.NAVY_LINE, 1.2)
K.text(s, 0.85, 0.67, 8.0, 0.24, "TAKEAWAYS", size=9.6, color="7DD3FC", bold=True, spacing=185)
K.text(s, 0.84, 1.02, 11.7, 1.22,
       "A rigorous replication. One clear improvement.\nA real working app.",
       size=29.5, color=K.WHITE, bold=True, line_spacing=1.02)

takeaways = [
    ("01", "Paper & replication",
     "2026 Information Sciences benchmark (12 approaches × 10 datasets). We replicate its three classical ISOT baselines under the 60/20/20 protocol."),
    ("02", "One structural improvement",
     "Lower-cased word TF-IDF → cased character 3–5-gram TF-IDF, same Linear SVM. F1 0.9824 → 0.9981; errors 122 → 13; p ≈ 9.2 × 10⁻²⁹; stable over 5 seeds."),
    ("03", "Product & course coverage",
     "Flask app with 4 models (primary: 9 errors on 5,733 chronological test rows), in-app offline chat assistant, 3 standalone NLP2 demos, 83 passing tests."),
]
ty = 2.55
for num, head, desc in takeaways:
    K.round_rect(s, 0.86, ty, 0.5, 0.5, fill="16345A", line=K.NAVY_LINE, radius=0.2)
    K.text(s, 0.86, ty + 0.1, 0.5, 0.3, num, size=10.8, color=K.GREEN_BRIGHT, bold=True, align="c", anchor="middle")
    K.text(s, 1.56, ty - 0.03, 7.0, 0.28, head, size=12.6, color=K.WHITE, bold=True)
    K.text(s, 1.56, ty + 0.29, 7.0, 0.67, desc, size=10.2, color="CBD5E1", line_spacing=1.1)
    ty += 1.27

# Q&A card
K.round_rect(s, 9.05, 2.58, 3.63, 3.4, fill=K.NAVY_CARD, line=K.NAVY_LINE, radius=0.08)
K.text(s, 9.32, 2.78, 3.1, 0.2, "QUESTIONS & LIVE DEMO", size=8.2, color="7DD3FC", bold=True, spacing=105)
K.text(s, 9.29, 3.03, 3.1, 0.85, "Q&A", size=46, color=K.WHITE, bold=True, line_spacing=0.92)
K.rect(s, 9.33, 3.96, 0.62, 0.06, fill=K.GREEN_BRIGHT, line=None)
K.text(s, 9.32, 4.22, 3.1, 0.95, [
    {"runs": "python app.py", "font": K.MONO, "size": 9.8, "color": "86EFAC", "bold": True},
    {"runs": "http://127.0.0.1:5057", "font": K.MONO, "size": 9.3, "color": "E2E8F0"},
    {"runs": "83 tests passing", "size": 9.2, "color": "94A3B8", "space_before": 5},
], line_spacing=1.12)

K.text(s, 0.86, 6.55, 11.8, 0.4,
       "Reference: Dell'Oglio, Bondielli, Marcelloni & Passaro · An Experimental Comparison of the Most Popular Approaches to Fake News Detection · Information Sciences 2026 · doi:10.1016/j.ins.2026.123407 · arXiv:2603.25501",
       size=7.9, color="94A3B8", line_spacing=1.08)
K.footer(s, 17, TOTAL, dark=True)
K.notes(s, """[~35 sec] To close: three messages. First, we took a 2026 Information Sciences benchmark paper and faithfully reproduced its three classical ISOT baselines. Second, we changed one thing — lower-cased word TF-IDF became cased character n-gram TF-IDF with the same Linear SVM — and F1 rose from 0.9824 to 0.9981 while errors dropped from 122 to 13, with p about 9.2e-29 and stability across five seeds. Third, it ships as a working Flask app with four models, a small offline chat assistant that explains the project and the latest result in English or Arabic, and three small demos covering the rest of NLP2. We are happy to take questions or run the live demo.""")


# --------------------------------------------------------------------------- save
prs.core_properties.title = "Fake News Detection on ISOT — 2026 Paper Replication & Improvement"
prs.core_properties.author = "NLP2 DS411 — 7-member team"
prs.core_properties.subject = "NLP2 final project presentation"
prs.core_properties.keywords = "NLP2, fake news detection, ISOT, character n-grams, TF-IDF, Linear SVM, 2026"
prs.core_properties.comments = "Generated by docs/make_presentation.py"
prs.save(OUT)
print(f"Saved {OUT.name} with {len(prs.slides)} slides ({OUT.stat().st_size/1024:.0f} KB)")

