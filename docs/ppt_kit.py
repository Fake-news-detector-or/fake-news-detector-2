"""Small helper kit for the NLP2 presentation generator (python-pptx).

Keeps the slide-building code in make_presentation.py focused on content.
"""
from pathlib import Path

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# --------------------------------------------------------------------------- palette
NAVY = "0B1F3A"
NAVY_CARD = "13294B"
NAVY_LINE = "2D4E76"
INK = "0F172A"
SLATE = "475569"
MUTED = "64748B"
LINE = "E2E8F0"
SOFT = "F8FAFC"
WHITE = "FFFFFF"
BLUE = "2563EB"
BLUE_DARK = "1D4ED8"
BLUE_SOFT = "EFF6FF"
BLUE_LINE = "BFDBFE"
SKY = "0EA5E9"
SKY_SOFT = "F0F9FF"
SKY_LINE = "BAE6FD"
GREEN = "059669"
GREEN_DARK = "047857"
GREEN_BRIGHT = "34D399"
GREEN_SOFT = "ECFDF5"
GREEN_LINE = "A7F3D0"
AMBER = "B45309"
AMBER_SOFT = "FFFBEB"
AMBER_LINE = "FDE68A"
PURPLE = "6D28D9"
PURPLE_SOFT = "F5F3FF"
PURPLE_LINE = "DDD6FE"
ROSE = "BE123C"
ROSE_SOFT = "FFF1F2"
ROSE_LINE = "FECDD3"
CHART_GRAY = "94A3B8"

FONT = "Segoe UI"
MONO = "Consolas"
ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
ANCHOR = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}


def rgb(hex_color):
    return RGBColor.from_string(hex_color.replace("#", ""))


def _style_run(run, size=12, color=INK, bold=False, italic=False, font=FONT, spacing=None):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    if spacing is not None:
        rPr = run._r.get_or_add_rPr()
        rPr.set("spc", str(int(spacing)))


def _add_runs(paragraph, runs, size, color, bold, font, spacing):
    """runs may be a string or a list of dicts with text/size/color/bold/italic/font."""
    if isinstance(runs, str):
        runs = [{"text": runs}]
    for spec in runs:
        run = paragraph.add_run()
        run.text = spec.get("text", "")
        _style_run(
            run,
            size=spec.get("size", size),
            color=spec.get("color", color),
            bold=spec.get("bold", bold),
            italic=spec.get("italic", False),
            font=spec.get("font", font),
            spacing=spec.get("spacing", spacing),
        )


def text(
    slide,
    x,
    y,
    w,
    h,
    paragraphs,
    size=12,
    color=INK,
    bold=False,
    font=FONT,
    align="l",
    anchor="top",
    line_spacing=1.05,
    space_after=0,
    spacing=None,
    margins=(0, 0, 0, 0),
    wrap=True,
):
    """Add a textbox.

    paragraphs can be a string, a list of strings, or a list of paragraph specs:
    {"runs": str | list[dict], "size":..., "color":..., "bold":...,
     "align":..., "space_before":..., "space_after":..., "line_spacing":...}
    A list of dicts without a "runs" key is treated as one paragraph of styled runs.
    """
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = wrap
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = [Inches(m) for m in margins]
    tf.vertical_anchor = ANCHOR[anchor]
    tf.clear()

    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    if paragraphs and isinstance(paragraphs, list) and all(isinstance(p, dict) and "text" in p for p in paragraphs):
        paragraphs = [{"runs": paragraphs}]

    for i, spec in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(spec, str):
            spec = {"runs": spec}
        p.alignment = ALIGN[spec.get("align", align)]
        p.line_spacing = spec.get("line_spacing", line_spacing)
        p.space_before = Pt(spec.get("space_before", 0))
        p.space_after = Pt(spec.get("space_after", space_after))
        _add_runs(
            p,
            spec.get("runs", ""),
            size=spec.get("size", size),
            color=spec.get("color", color),
            bold=spec.get("bold", bold),
            font=spec.get("font", font),
            spacing=spec.get("spacing", spacing),
        )
    return box


def rect(slide, x, y, w, h, fill=None, line=None, line_w=0.75, shape=MSO_SHAPE.RECTANGLE, radius=None):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    # Clear any default text padding; these shapes are decorative/backgrounds.
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    if tf.paragraphs[0].runs:
        tf.paragraphs[0].runs[0].text = ""
    return shp


def round_rect(slide, x, y, w, h, fill=WHITE, line=None, line_w=0.75, radius=0.09):
    return rect(slide, x, y, w, h, fill=fill, line=line, line_w=line_w, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=radius)


def circle(slide, x, y, d, fill, line=None, line_w=0.75):
    return rect(slide, x, y, d, d, fill=fill, line=line, line_w=line_w, shape=MSO_SHAPE.OVAL)


def pill(slide, x, y, w, h, label, fill=BLUE_SOFT, color=BLUE, line=None, size=8.5, bold=True, spacing=70):
    shp = round_rect(slide, x, y, w, h, fill=fill, line=line, radius=0.5)
    tf = shp.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(p, label, size=size, color=color, bold=bold, font=FONT, spacing=spacing)
    return shp


def hline(slide, x, y, w, color=LINE, weight=0.012):
    return rect(slide, x, y, w, weight, fill=color, line=None)


def vline(slide, x, y, h, color=LINE, weight=0.012):
    return rect(slide, x, y, weight, h, fill=color, line=None)


def arrow_shape(slide, x, y, w=0.3, h=0.22, color=BLUE):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(color)
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def connector(slide, x1, y1, x2, y2, color=LINE, width=1.0):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = rgb(color)
    conn.line.width = Pt(width)
    return conn


def image_fit(slide, path, x, y, w, h, border=False, bg=None):
    """Place an image preserving aspect ratio, centered in the given box."""
    from PIL import Image

    path = Path(path)
    iw, ih = Image.open(path).size
    src_ratio = iw / ih
    box_ratio = w / h
    if src_ratio >= box_ratio:
        pw, ph = w, w / src_ratio
        px, py = x, y + (h - ph) / 2
    else:
        ph, pw = h, h * src_ratio
        px, py = x + (w - pw) / 2, y
    if bg:
        rect(slide, x, y, w, h, fill=bg, line=None)
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))
    if border:
        shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(px), Inches(py), Inches(pw), Inches(ph))
        shp.fill.background()
        shp.line.color.rgb = rgb(LINE)
        shp.line.width = Pt(0.75)
        shp.shadow.inherit = False
    return pic


def header(slide, eyebrow, title, page, total=17):
    text(slide, 0.65, 0.34, 11.8, 0.24, eyebrow, size=9.5, color=BLUE, bold=True, spacing=135)
    text(slide, 0.65, 0.59, 12.05, 0.6, title, size=25.5, color=NAVY, bold=True, line_spacing=0.98)
    hline(slide, 0.65, 1.32, 12.03, LINE, 0.014)
    footer(slide, page, total)


def footer(slide, page, total=17, dark=False):
    c = "94A3B8" if dark else MUTED
    line_c = NAVY_LINE if dark else LINE
    hline(slide, 0.65, 7.12, 12.03, line_c, 0.008)
    text(
        slide, 0.65, 7.18, 9.5, 0.18,
        "Fake News Detection on ISOT  ·  NLP2 DS411  ·  2026/2027",
        size=8, color=c,
    )
    text(slide, 10.2, 7.18, 2.48, 0.18, f"{page:02d} / {total:02d}", size=8, color=c, align="r")


def data_table(
    slide,
    x,
    y,
    w,
    headers,
    rows,
    col_ratios=None,
    row_h=0.5,
    header_h=0.42,
    body_size=11,
    header_size=9.5,
    highlight=None,
    highlight_fill=GREEN_SOFT,
    highlight_bar=GREEN,
    header_fill=NAVY,
    header_color=WHITE,
    first_align="l",
    zebra=True,
    bold_last_col=False,
    row_text_colors=None,
):
    """Flat custom table built from shapes, for precise typography and colour."""
    if col_ratios is None:
        col_ratios = [2.2] + [1.0] * (len(headers) - 1)
    total = sum(col_ratios)
    widths = [w * r / total for r in col_ratios]
    xs = [x]
    for cw in widths[:-1]:
        xs.append(xs[-1] + cw)

    # Header
    hdr = round_rect(slide, x, y, w, header_h, fill=header_fill, line=None, radius=0.1)
    for j, htxt in enumerate(headers):
        al = first_align if j == 0 else "c"
        text(slide, xs[j] + (0.14 if j == 0 else 0), y + 0.02, widths[j] - (0.14 if j == 0 else 0), header_h - 0.04, htxt,
             size=header_size, color=header_color, bold=True, align=al, anchor="middle", spacing=40)

    # Body rows
    ry = y + header_h + 0.03
    for i, row in enumerate(rows):
        fill = WHITE if (i % 2 == 0 or not zebra) else SOFT
        if highlight is not None and i == highlight:
            fill = highlight_fill
        rect(slide, x, ry, w, row_h, fill=fill, line=None)
        if highlight is not None and i == highlight:
            rect(slide, x, ry, 0.055, row_h, fill=highlight_bar, line=None)
        for j, val in enumerate(row):
            al = first_align if j == 0 else "c"
            color = INK
            if row_text_colors and j in row_text_colors:
                color = row_text_colors[j]
            bold = (highlight is not None and i == highlight) or (bold_last_col and j == len(row) - 1)
            if j == 0:
                color = NAVY
            text(slide, xs[j] + (0.14 if j == 0 else 0), ry + 0.02, widths[j] - (0.14 if j == 0 else 0), row_h - 0.04, str(val),
                 size=body_size, color=color, bold=bold, align=al, anchor="middle")
        hline(slide, x, ry + row_h, w, LINE, 0.008)
        ry += row_h
    return ry


def notes(slide, content):
    slide.notes_slide.notes_text_frame.text = content


def make_chart(path):
    """Generate the 5-seed ablation chart with the presentation palette."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Paper SVM\n(word TF-IDF)", "Cased words", "Cased words\n+ style", "Final: cased\nchar n-grams"]
    means = [0.9817, 0.9934, 0.9959, 0.9985]
    stds = [0.0018, 0.0008, 0.0009, 0.0006]
    colors = ["#94A3B8", "#60A5FA", "#A78BFA", "#10B981"]

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=260)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = range(len(labels))
    bars = ax.bar(x, means, yerr=stds, width=0.58, color=colors, edgecolor="white", linewidth=1.0,
                  error_kw=dict(ecolor="#0F172A", elinewidth=1.25, capsize=5, capthick=1.25), zorder=3)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.0011, f"{m:.4f}", ha="center", va="bottom", fontsize=11.5,
                fontweight="bold", color="#0F172A", zorder=5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=10.2, color="#334155")
    ax.set_ylim(0.976, 1.0025)
    ax.set_yticks([0.98, 0.985, 0.99, 0.995, 1.00])
    ax.set_yticklabels(["0.980", "0.985", "0.990", "0.995", "1.000"], fontsize=9.5, color="#64748B")
    ax.set_ylabel("Test F1", fontsize=10, color="#64748B", labelpad=8)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="both", length=0, pad=7)
    fig.tight_layout(pad=0.45)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path
