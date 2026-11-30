import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.io import open_file

MM = 1 / 25.4                                   # inches per millimetre
WIDTH_1COL, WIDTH_2COL, MAX_HEIGHT = 89 * MM, 183 * MM, 170 * MM
FS_PANEL, FS_LABEL, FS_TICK, FS_ANNOT = 8, 7, 6, 6          # pt
LW_AXIS, LW_DATA, LW_REF = 0.5, 1.0, 0.5                    # pt

# Okabe-Ito vermilion and blue (colour-blind safe) on a neutral grey scale. A hue is used only
# where it carries the direction of effect; everything else is black or grey.
C_INK = "#000000"
C_LOF, C_OPP = "#D55E00", "#0072B2"             # LoF-like direction / opposite direction
C_GREY, C_GREY_LIGHT = "#8c8c8c", "#d0d0d0"     # reference or null / background
C_SEQ4 = ["#b0b0b0", "#808080", "#505050", "#000000"]       # ordinal ramp, evenly spaced in lightness


def use_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS_TICK, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_ANNOT,
        "mathtext.default": "regular", "axes.unicode_minus": True,
        "text.color": C_INK, "axes.labelcolor": C_INK, "axes.edgecolor": C_INK,
        "xtick.color": C_INK, "ytick.color": C_INK, "xtick.labelcolor": C_INK, "ytick.labelcolor": C_INK,
        "axes.linewidth": LW_AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "axes.labelpad": 2.5, "axes.titleweight": "normal",
        "xtick.major.width": LW_AXIS, "ytick.major.width": LW_AXIS,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": LW_DATA, "lines.markersize": 3, "patch.linewidth": 0,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.0, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": None,     # no cropping: page = print size
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",   # text stays editable text
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def panel_label(ax, letter, dx=-28.0, dy=4.0):
    """Bold lower-case panel letter, offset from the top-left corner of the axes in points."""
    from matplotlib.transforms import ScaledTranslation
    tr = ax.transAxes + ScaledTranslation(dx / 72, dy / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter, transform=tr, fontsize=FS_PANEL, fontweight="bold", color=C_INK,
            va="bottom", ha="left")


def save_figure(fig, name, fig_dir, formats=("pdf", "svg", "png")):
    """Write the figure at its exact physical size (vector PDF and SVG, plus a 600 dpi preview).
    fig_dir is a local folder or a gs:// prefix."""
    for ext in formats:
        with open_file(f"{fig_dir.rstrip('/')}/{name}.{ext}", "wb") as f:
            fig.savefig(f, format=ext)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"[fig] {name}: {w / MM:.0f} x {h / MM:.0f} mm ({', '.join(formats)})")


def spread_labels(y, min_gap):
    """Move label positions apart, top down, until neighbours are at least min_gap apart."""
    order = np.argsort(y)[::-1]
    out = np.array(y, float)
    for prev, cur in zip(order[:-1], order[1:]):
        out[cur] = min(out[cur], out[prev] - min_gap)
    return out


# ---------------------------------------------------------------------------
# intervals
# ---------------------------------------------------------------------------
def boot_ci(fn, n, n_boot=1000, seed=0):
    """Percentile CI for fn(idx) over bootstrap resamples of range(n)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        try:
            vals.append(fn(rng.integers(0, n, n)))
        except ValueError:
            pass
    return np.nanpercentile(vals, [2.5, 97.5])


def wilson(k, n, z=1.96):
    """Wilson interval of a proportion."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
