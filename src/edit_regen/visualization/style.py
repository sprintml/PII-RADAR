"""Paper typography and encodings: TeX-point widths, the 9/8/7 pt font hierarchy, a CVD-friendly palette."""

from __future__ import annotations

from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")

TEX_PT_PER_IN = 72.27
FONT_SIZE_MAIN_PT = 9.0  # axis labels and legends are one point smaller, ticks two
LINE_WIDTH_PT = 1.25
MARKER_SIZE_PT = 5
COLORS = (
    "#139FCD",
    "#FFD166",
    "#CE123E",
    "#052B38",
    "#06EFB1",
    "#8B4513",
    "#4B0082",
    "#B0C4DE",
)
INK = COLORS[3]
MARKERS = ("o", "d", "x", "+", "s", "^", "v", "<")
# The PII types every figure draws, in the order they take colours and markers.
PII_LABELS = {
    "credit_card|number": "Credit Card Number",
    "email": "Email",
    "phone_number": "Phone Number",
    "public_ipv4": "IP Address",
    "name": "Name",
}
PII_ORDER = tuple(PII_LABELS)


def font_sizes(main=FONT_SIZE_MAIN_PT):
    return {
        "font.size": main,
        "axes.titlesize": main - 1,
        "axes.labelsize": main - 1,
        "legend.fontsize": main - 1,
        "xtick.labelsize": main - 2,
        "ytick.labelsize": main - 2,
    }


@contextmanager
def paper_style(dpi=300):
    with matplotlib.rc_context(
        {
            **font_sizes(),
            "axes.prop_cycle": matplotlib.cycler(color=COLORS),
            "figure.dpi": dpi,
            "lines.linewidth": LINE_WIDTH_PT,
            "patch.linewidth": LINE_WIDTH_PT,
            "lines.markersize": MARKER_SIZE_PT,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.borderpad": 0.1,
            "legend.borderaxespad": 0.2,
            "legend.labelspacing": 0.2,
            "legend.columnspacing": 1.0,
            "legend.handletextpad": 0.5,
            "savefig.dpi": "figure",
            "savefig.pad_inches": 0.0,
            "grid.color": "#c0c0c0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.25,
            "grid.alpha": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            # Export quality, not appearance: embedded TrueType text in the PDF.
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    ):
        yield
