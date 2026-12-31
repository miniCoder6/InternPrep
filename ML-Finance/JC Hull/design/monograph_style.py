"""Matplotlib house style for the Quantitative Finance Mastery Monograph.

    import monograph_style as ms
    fig, ax = ms.figure("text")            # 136 mm wide, drawn at final size
    ax.plot(S, c, color=ms.CALL)
    ms.end_label(ax, S[-1], c[-1], "Call value today")
    ms.save(fig, "ch15_b_call_value")

Rules and reasons: DESIGN_SPEC.md, section 5.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
MM = 1 / 25.4

# Text and surfaces
INK, QUIET, RULE, PAPER = "#000000", "#565956", "#BFC5B8", "#FFFFFF"
PAD, PAD_LINE, PLUM = "#EEF4E0", "#D3DFBC", "#5B1A4A"

# Data colours: the entity owns the colour in every chapter
CALL, PUT, HEDGE, OTHER = "#1F63C6", "#C75B00", "#12946F", "#9B3FA0"
SERIES = [CALL, PUT, HEDGE, OTHER]      # validated in this order; there is no fifth
TOTAL = INK                             # net position / portfolio

# Ordered magnitude (tranches, tenors, density) and signed quantities
SEQ = LinearSegmentedColormap.from_list("mono_seq", ["#F1DCEB", "#D79BC4", "#B05A98", "#83306C", "#4A123B"])
DIV = LinearSegmentedColormap.from_list("mono_div", ["#A34A00", "#E3A36B", "#EDEEEB", "#83A9E0", "#164C9C"])

WIDTH = {"half": 65, "text": 136, "wide": 170}   # mm

for _f in (HERE / "fonts").glob("MonographSans-*.ttf"):
    font_manager.fontManager.addfont(str(_f))

RC = {
    "font.family": ["Monograph Sans", "DejaVu Sans"], "font.size": 8,
    "mathtext.fontset": "cm",                    # same letterforms as KaTeX on the page
    "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 7,
    "axes.labelsize": 8, "axes.labelcolor": INK, "axes.labelpad": 4,
    "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": "#DFE3DA", "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.prop_cycle": mpl.cycler(color=SERIES), "axes.unicode_minus": True,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.size": 0,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.markersize": 6, "patch.linewidth": 0,
    "legend.frameon": False, "legend.fontsize": 8, "legend.handlelength": 1.6,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "figure.constrained_layout.use": True,
    "savefig.facecolor": PAPER, "svg.fonttype": "path", "svg.hashsalt": "monograph", "pdf.fonttype": 42,
}
mpl.rcParams.update(RC)


def figure(width="text", height=None, **subplots_kw):
    """Figure at a permitted width. Height in mm; default is 0.56 x width."""
    w = WIDTH[width]
    return plt.subplots(figsize=(w * MM, (height or w * 0.56) * MM), **subplots_kw)


def label(ax, x, y, text, dx=0, dy=0, ha="left", va="center", **kw):
    """Text at a data point, offset in points. Always ink, never the series colour."""
    return ax.annotate(text, (x, y), (dx, dy), textcoords="offset points",
                       ha=ha, va=va, annotation_clip=False, color=kw.pop("color", INK), **kw)


def end_label(ax, x, y, text, dy=0):
    """Name a line at its right-hand end. Prefer this to a legend for up to 4 lines."""
    return label(ax, x, y, text, dx=5, dy=dy)


def point(ax, x, y, color, text=None, **kw):
    """Marker with a white ring so it stays legible on a line."""
    ax.plot([x], [y], "o", ms=6.5, mfc=color, mec=PAPER, mew=1.3, zorder=5, clip_on=False)
    if text:
        label(ax, x, y, text, **{"dx": 7, "dy": -7, **kw})


def reference(ax, value, text, axis="x", at=1.0, **kw):
    """Dashed reference (strike, barrier, mean). Dashes mean nothing else in this book."""
    line = ax.axvline if axis == "x" else ax.axhline
    line(value, color=QUIET, lw=0.9, ls=(0, (5, 3)), zorder=1)
    if axis == "x":
        ax.annotate(text, (value, at), (3, 0), xycoords=("data", "axes fraction"),
                    textcoords="offset points", ha=kw.get("ha", "left"), va=kw.get("va", "top"))
    else:
        ax.annotate(text, (at, value), (0, 3), xycoords=("axes fraction", "data"),
                    textcoords="offset points", ha=kw.get("ha", "right"), va="bottom")


def zero_line(ax):
    """Break-even axis for profit diagrams."""
    ax.axhline(0, color=INK, lw=0.6, zorder=1.5)


def plate(x, y, mark=None, ylim=None, floor=True, second=None):
    """Full-bleed chapter opener, 210 x 118 mm: one curve on the pad grid.

    No text: the chapter title is directly below. `mark` is an x value to drop
    a line from (strike, mean, barrier); `second` is an optional fine curve.
    """
    fig = plt.figure(figsize=(210 * MM, 118 * MM), facecolor=PAD, layout="none")
    grid = fig.add_axes([0, 0, 1, 1]); grid.set(xlim=(0, 210), ylim=(0, 118)); grid.axis("off")
    for g in range(0, 211, 5):
        grid.axvline(g, color=PAD_LINE, lw=0.9 if g % 25 == 0 else 0.35)
    for g in range(3, 119, 5):
        grid.axhline(g, color=PAD_LINE, lw=0.9 if (g - 3) % 25 == 0 else 0.35)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    lo, hi = ylim or (min(y) - 0.18 * (max(y) - min(y)), max(y) + 0.15 * (max(y) - min(y)))
    ax.set(xlim=(x[0], x[-1]), ylim=(lo, hi))
    if floor:
        ax.axhline(0, color=INK, lw=0.8)
    if second is not None:
        ax.plot(x, second, color=PLUM, lw=1)
    ax.plot(x, y, color=PLUM, lw=4.5, solid_joinstyle="miter", solid_capstyle="butt")
    if mark is not None:
        import numpy as np
        ax.plot([mark, mark], [0, np.interp(mark, x, y)], color=INK, lw=0.8)
    return fig


def save(fig, name, png=False):
    """Write figures/<name>.svg (and a 300 dpi PNG if asked) without cropping."""
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    if png:
        fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
