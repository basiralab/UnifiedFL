"""Build the paper's method figure as an editable PowerPoint deck.

One layout specification is rendered twice: to .pptx (every box and arrow is a
real, editable shape) and to .png (so the layout can be checked without
PowerPoint). Both come from the same primitive list, so they cannot diverge.

Panel (a) the three learning paradigms, which differ by exactly one component.
Panel (b) how GFL works at one client and the server.

Usage:
    python experiments/make_method_figure.py
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "paper" / "figures"
W, H = 13.33, 7.5                      # slide size, inches, origin top-left

# Okabe-Ito, colorblind safe, matching the result figures
BLUE, VERM, GREEN, PINK, ORANGE = "0072B2", "D55E00", "009E73", "CC79A7", "E69F00"
GREY, DARK, LIGHT, WHITE = "666666", "2B2B2B", "F4F4F4", "FFFFFF"
BLUE_L, ORANGE_L = "D6E9F5", "FBE6C4"

FONT = "Arial"

# ---------------------------------------------------------------- primitives
shapes: list[dict] = []


def box(x, y, w, h, text="", fill=WHITE, line=GREY, tcol=DARK, size=11,
        bold=False, round_=True, dash=False, lw=1.0, align="c"):
    shapes.append(dict(kind="box", x=x, y=y, w=w, h=h, text=text, fill=fill,
                       line=line, tcol=tcol, size=size, bold=bold,
                       round_=round_, dash=dash, lw=lw, align=align))


def label(x, y, text, size=11, bold=False, tcol=DARK, align="l", italic=False):
    shapes.append(dict(kind="label", x=x, y=y, text=text, size=size, bold=bold,
                       tcol=tcol, align=align, italic=italic))


def arrow(x1, y1, x2, y2, color=GREY, lw=1.4, double=False, dash=False):
    shapes.append(dict(kind="arrow", x1=x1, y1=y1, x2=x2, y2=y2, color=color,
                       lw=lw, double=double, dash=dash))


def line(x1, y1, x2, y2, color=GREY, lw=1.0, dash=True):
    shapes.append(dict(kind="line", x1=x1, y1=y1, x2=x2, y2=y2, color=color,
                       lw=lw, dash=dash))


def node(cx, cy, r, text, fill, tcol=WHITE, size=9):
    shapes.append(dict(kind="node", cx=cx, cy=cy, r=r, text=text, fill=fill,
                       tcol=tcol, size=size))


# ================================================================= panel (a)
label(0.42, 0.24, "(a)  Three learning paradigms, differing by exactly one component",
      size=15, bold=True)

FAM = [("CNN", GREEN), ("ViT", VERM), ("Mixer", PINK)]
GX = [0.45, 4.83, 9.21]                # left edge of each paradigm group
GW = 3.67                              # group width
TITLES = ["Individual", "GL  (Graph-Local)", "GFL  (ours)"]
NOTES = ["no GNN, nothing leaves the client",
         "GNN runs locally, never leaves the client",
         "only $g_\\phi$ is communicated and averaged"]

for gi, (gx, title, note) in enumerate(zip(GX, TITLES, NOTES)):
    box(gx, 0.58, GW, 2.46, fill=WHITE, line="BBBBBB", round_=True, lw=0.9)
    label(gx + GW / 2, 0.78, title, size=13, bold=True, align="c",
          tcol=BLUE if gi == 2 else DARK)

    if gi == 2:                                    # server, only for GFL
        box(gx + 0.72, 1.24, 2.23, 0.42, "server:  average $g_\\phi$",
            fill=DARK, line=DARK, tcol=WHITE, size=10, bold=True)
    else:                                          # keep the contrast explicit
        box(gx + 0.72, 1.24, 2.23, 0.42, "no server", fill=WHITE,
            line="DDDDDD", tcol="AAAAAA", size=9.5, dash=True, lw=0.9)

    for ci, (fam, col) in enumerate(FAM):          # three clients
        cx, cy = gx + 0.30 + ci * 1.10, 2.02
        box(cx, cy, 0.92, 0.86, fill=LIGHT, line=GREY, lw=0.9)
        box(cx + 0.10, cy + 0.10, 0.72, 0.34, fam, fill=WHITE, line=col,
            tcol=col, size=10, bold=True, lw=1.6)
        if gi == 0:
            label(cx + 0.46, cy + 0.62, "no GNN", size=8, align="c", tcol="AAAAAA")
        else:
            box(cx + 0.10, cy + 0.50, 0.72, 0.28, "$g_\\phi$", fill=BLUE_L,
                line=BLUE, tcol=BLUE, size=9, bold=True, lw=1.2)
        if gi == 2:
            arrow(cx + 0.46, 2.00, cx + 0.46, 1.68, color=BLUE, lw=1.5,
                  double=True)

    label(gx + GW / 2, 2.94, note, size=9.5, align="c", tcol=GREY, italic=True)

line(0.45, 3.22, W - 0.45, 3.22, color="CCCCCC", lw=1.0, dash=False)

# ================================================================= panel (b)
label(0.42, 3.44, "(b)  How GFL works, at one client and the server",
      size=15, bold=True)

# ---- client k: everything inside stays private ----
box(0.45, 3.92, 4.05, 3.02, fill=WHITE, line=GREY, dash=True, lw=1.3)
label(0.62, 4.06, "client $k$   (private)", size=11, bold=True, align="l")
label(0.72, 4.32, "backbone $f_{\\theta_k}$", size=10, bold=True, align="l")
label(2.14, 4.32, "feature adjustment", size=10, bold=True, tcol="8A5A00",
      align="l")

for i, b in enumerate(["block 1", "block 2", "block 3", "block 4"]):
    by = 4.52 + i * 0.50
    box(0.72, by, 1.18, 0.38, b, fill=LIGHT, line=GREY, size=9.5)
    box(2.14, by, 1.06, 0.38, "adapter", fill=ORANGE_L, line=ORANGE,
        tcol="8A5A00", size=9, lw=1.2)
    arrow(1.90, by + 0.19, 2.14, by + 0.19, color=GREY, lw=1.1)

label(0.62, 6.76, "$\\theta_k$, adapter and $\\alpha_k$ stay on the client",
      size=9.5, tcol=GREY, italic=True, align="l")

# ---- architecture graph ----
arrow(3.35, 5.48, 4.78, 5.48, color=GREY, lw=1.5)
label(4.06, 5.02, "represented as", size=9.5, align="c", tcol=GREY, italic=True)
label(4.06, 5.20, "a graph", size=9.5, align="c", tcol=GREY, italic=True)

box(4.85, 4.30, 2.20, 1.95, fill=WHITE, line=GREY, lw=1.0)
label(5.95, 4.44, "architecture graph $G_k$", size=10, bold=True, align="c")
for (nx, ny), t in zip([(5.40, 5.05), (6.50, 5.05), (5.40, 5.72), (6.50, 5.72)],
                       ["1", "2", "3", "4"]):
    node(nx, ny, 0.20, t, GREEN)
line(5.40, 5.05, 6.50, 5.05, color=GREY, lw=1.2, dash=False)
line(6.50, 5.05, 6.50, 5.72, color=GREY, lw=1.2, dash=False)
line(6.50, 5.72, 5.40, 5.72, color=GREY, lw=1.2, dash=False)
label(5.95, 6.08, "nodes = adjustable blocks", size=8.5, align="c", tcol=GREY)

# ---- shared GNN and the server above it ----
arrow(7.05, 5.10, 7.55, 5.10, color=GREY, lw=1.5)
box(7.55, 4.70, 3.50, 0.80,
    "shared GNN  $g_\\phi$\n3-layer GAT, $\\approx$88k params",
    fill=BLUE, line=BLUE, tcol=WHITE, size=11, bold=True)
box(7.55, 3.62, 3.50, 0.55,
    "server:  average $g_\\phi$ across clients,\nweighted by $n_k$",
    fill=DARK, line=DARK, tcol=WHITE, size=10, bold=True)
arrow(9.30, 4.70, 9.30, 4.17, color=BLUE, lw=1.8, double=True)
label(9.48, 4.42, "only $g_\\phi$ is communicated", size=9.5, tcol=BLUE,
      italic=True, align="l")

# ---- GNN output routed back to the adapters ----
arrow(9.30, 5.50, 9.30, 6.33, color=BLUE, lw=1.5)
box(7.95, 6.33, 2.55, 0.44, "scale $\\gamma$, shift $\\beta$  per block",
    fill=BLUE_L, line=BLUE, tcol=BLUE, size=10, bold=True)
arrow(7.95, 6.55, 3.30, 6.55, color=BLUE, lw=1.5)
box(4.85, 7.00, 4.00, 0.40,
    "$h \\leftarrow h + \\alpha_k(\\gamma \\odot h + \\beta)$,   gate $\\alpha_k$ starts at 0",
    fill=WHITE, line=ORANGE, tcol=DARK, size=10.5, lw=1.2)

label(10.72, 6.42, "GFL starts exactly at Individual", size=9.5, tcol=GREY,
      italic=True, align="l")
label(10.72, 6.64, "and opens the gate only if it helps", size=9.5, tcol=GREY,
      italic=True, align="l")


# =============================================================== renderers
def to_pptx(path: Path) -> None:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

    def rgb(h):
        return RGBColor.from_string(h)

    def strip_tex(t):
        for a, b in [("$", ""), ("\\phi", "φ"), ("\\gamma", "γ"),
                     ("\\beta", "β"), ("\\alpha", "α"),
                     ("\\theta", "θ"), ("\\odot", "⊙"),
                     ("\\leftarrow", "←"), ("\\approx", "≈"),
                     ("_k", "ₖ"), ("_\\phi", "φ"), ("g_", "g"),
                     ("f_{", "f"), ("}", ""), ("{", "")]:
            t = t.replace(a, b)
        return t

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    for s in shapes:
        if s["kind"] in ("box", "node"):
            if s["kind"] == "node":
                x, y = s["cx"] - s["r"], s["cy"] - s["r"]
                w = h = 2 * s["r"]
                form = MSO_SHAPE.OVAL
                fill, linec, tcol, size, bold = s["fill"], s["fill"], s["tcol"], s["size"], True
                dash, lw = False, 1.0
            else:
                x, y, w, h = s["x"], s["y"], s["w"], s["h"]
                form = MSO_SHAPE.ROUNDED_RECTANGLE if s["round_"] else MSO_SHAPE.RECTANGLE
                fill, linec, tcol = s["fill"], s["line"], s["tcol"]
                size, bold, dash, lw = s["size"], s["bold"], s["dash"], s["lw"]
            sh = slide.shapes.add_shape(form, Inches(x), Inches(y),
                                        Inches(w), Inches(h))
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
            sh.line.color.rgb = rgb(linec)
            sh.line.width = Pt(lw)
            if dash:
                from pptx.enum.dml import MSO_LINE_DASH_STYLE
                sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            if s["round_"] if s["kind"] == "box" else False:
                try:
                    sh.adjustments[0] = 0.12
                except (IndexError, ValueError):
                    pass
            tf = sh.text_frame
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.margin_left = tf.margin_right = Inches(0.03)
            tf.margin_top = tf.margin_bottom = 0
            for i, ln in enumerate(strip_tex(s["text"]).split("\n")):
                para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                para.alignment = PP_ALIGN.CENTER
                r = para.add_run()
                r.text = ln
                r.font.size = Pt(size if i == 0 else size - 1.5)
                r.font.bold = bold and i == 0
                r.font.color.rgb = rgb(tcol)
                r.font.name = FONT

        elif s["kind"] == "label":
            tw = 3.2 if s["align"] == "c" else 4.6
            tb = slide.shapes.add_textbox(Inches(s["x"] - (tw / 2 if s["align"] == "c" else 0)),
                                          Inches(s["y"] - 0.13), Inches(tw), Inches(0.30))
            tf = tb.text_frame
            tf.word_wrap = False
            tf.margin_left = tf.margin_right = 0
            tf.margin_top = tf.margin_bottom = 0
            para = tf.paragraphs[0]
            para.alignment = PP_ALIGN.CENTER if s["align"] == "c" else PP_ALIGN.LEFT
            r = para.add_run()
            r.text = strip_tex(s["text"])
            r.font.size = Pt(s["size"])
            r.font.bold = s["bold"]
            r.font.italic = s.get("italic", False)
            r.font.color.rgb = rgb(s["tcol"])
            r.font.name = FONT

        else:                                          # arrow / line
            con = slide.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT, Inches(s["x1"]), Inches(s["y1"]),
                Inches(s["x2"]), Inches(s["y2"]))
            con.line.color.rgb = rgb(s["color"])
            con.line.width = Pt(s["lw"])
            if s["kind"] == "arrow":
                el = con.line._get_or_add_ln()
                from pptx.oxml.ns import qn
                import copy
                tail = el.makeelement(qn("a:tailEnd"), {"type": "triangle",
                                                        "w": "med", "len": "med"})
                el.append(tail)
                if s["double"]:
                    head = el.makeelement(qn("a:headEnd"), {"type": "triangle",
                                                            "w": "med", "len": "med"})
                    el.insert(0, head)
            if s.get("dash"):
                from pptx.enum.dml import MSO_LINE_DASH_STYLE
                con.line.dash_style = MSO_LINE_DASH_STYLE.DASH

    prs.save(path)
    print("wrote", path)


def to_png(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

    def c(h):
        return "#" + h

    for s in shapes:
        if s["kind"] == "box":
            style = f"round,pad=0,rounding_size={0.08 if s['round_'] else 0}"
            ax.add_patch(FancyBboxPatch(
                (s["x"], s["y"]), s["w"], s["h"], boxstyle=style,
                facecolor=c(s["fill"]), edgecolor=c(s["line"]),
                linewidth=s["lw"], linestyle="--" if s["dash"] else "-",
                mutation_aspect=1))
            if s["text"]:
                ax.text(s["x"] + s["w"] / 2, s["y"] + s["h"] / 2,
                        s["text"].replace("\n", "\n"), ha="center", va="center",
                        fontsize=s["size"], color=c(s["tcol"]),
                        fontweight="bold" if s["bold"] else "normal")
        elif s["kind"] == "node":
            ax.add_patch(Circle((s["cx"], s["cy"]), s["r"], facecolor=c(s["fill"]),
                                edgecolor=c(s["fill"])))
            ax.text(s["cx"], s["cy"], s["text"], ha="center", va="center",
                    fontsize=s["size"], color=c(s["tcol"]), fontweight="bold")
        elif s["kind"] == "label":
            ax.text(s["x"], s["y"] + 0.05, s["text"],
                    ha="center" if s["align"] == "c" else "left", va="center",
                    fontsize=s["size"], color=c(s["tcol"]),
                    fontweight="bold" if s["bold"] else "normal",
                    style="italic" if s.get("italic") else "normal")
        else:
            style = "<->" if (s["kind"] == "arrow" and s["double"]) else \
                    ("-|>" if s["kind"] == "arrow" else "-")
            ax.add_patch(FancyArrowPatch(
                (s["x1"], s["y1"]), (s["x2"], s["y2"]), arrowstyle=style,
                mutation_scale=11, color=c(s["color"]), lw=s["lw"],
                linestyle="--" if s.get("dash") else "-",
                shrinkA=0, shrinkB=0))

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    to_pptx(OUT / "method_figure.pptx")
    to_png(OUT / "method_figure_preview.png")
