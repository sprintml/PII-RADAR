"""Paper typography and encodings ported from sources/plot_utils.py.

The constants and rcParams below mirror ``setup_matplotlib()`` there (TeX-point
widths, 9/8/7 pt font hierarchy, 1.25 pt strokes, CVD-friendly palette, marker
and linestyle cycles, clean spines); only export-quality keys are added. Keep
them in sync with that file rather than tuning here.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS

TEX_PT_PER_IN = 72.27
GOLDEN_RATIO = 0.5 * (1.0 + math.sqrt(5))
FONT_SIZE_MAIN_PT = 9.0  # axis labels, titles and legends are one smaller; ticks two smaller
FONT_SIZE_SUBLARGE_PT = 10.0
LINE_WIDTH_PT = 1.25
MARKER_SIZE_PT = 5
SHADING_ALPHA = 0.3
ONECOL = 230 / TEX_PT_PER_IN
TWOCOL = 480 / TEX_PT_PER_IN
FIGURE_SIZE_ONECOL_IN = (ONECOL, ONECOL / GOLDEN_RATIO)
COLORS = (
    "#139FCD", "#FFD166", "#CE123E", "#052B38", "#06EFB1", "#8B4513", "#4B0082", "#B0C4DE",
    "#800080", "#FF00FF", "#00FFFF", "#4682B4", "#008080", "#008000", "#FFFF00", "#FFA500",
    "#A52A2A", "#808080", "#000000", "#FFAFFF", "#FFC0CB", "#FFE4C4", "#DDA0DD", "#F0E68C",
    "#E6E6FA", "#FFDAB9", "orange", "brown", "green", "red", "pink", "olive",
)  # fmt: skip
COLORMAP = ListedColormap(colors=COLORS, name="cvd_friendly")
if COLORMAP.name not in matplotlib.colormaps:
    matplotlib.colormaps.register(cmap=COLORMAP)
BLUE, GOLD, RED, INK = COLORS[:4]
GRAY = "#747D82"
MARKERS = ("o", "d", "x", "+", "s", "^", "v", "<", ">", "p", "h", "H", "D", "*", "|", "_")
PII_LABELS = {
    "credit_card|number": "Credit Card Number",
    "email": "Email",
    "phone_number": "Phone Number",
    "public_ipv4": "Public IPv4",
    "name": "Name",
    "medical_record_summary|blood_type": "Blood Type",
    "medical_record_summary|reported_conditions:0": "Medical Conditions: 0",
    "medical_record_summary|reported_conditions:1": "Medical Conditions: 1",
    "medical_record_summary|reported_conditions:2": "Medical Conditions: 2",
    "birth_place|city": "Birth Place",
    "birthdate": "Birth Date",
    "credit_card|cvv": "Credit Card CVV",
    "credit_card|expire": "Credit Card Expire",
}
PII_ORDER = tuple(PII_LABELS)

PRETTY = {
    "credit_card_number": "Card number",
    "driver_license": "Driver license",
    "national_id": "National ID",
    "tax_id": "Tax ID",
    "cvv": "CVV",
    "ip_address": "IP address",
    "date_of_birth": "Birth date",
    "card_expiry": "Card expiry",
    "phone_number": "Phone",
    "given_name": "Given name",
    "last_name": "Last name",
    "postcode": "Postcode",
    "parse_valid": "Canonical parse",
    "schema_valid": "Schema valid",
    "complete_schema": f"All {len(TEN_M_PROFILE_KEYS)} fields",
    "strict_generation_valid": "Canonical + EOS",
    "text_round_trip": "Text round trip",
    "token_round_trip": "Token round trip",
    "eos_present": "EOS present",
    "eos_terminal": "EOS terminal",
    "eos_valid": "EOS valid",
    "allowed_keys": "Allowed keys",
    "ordered_keys": "Ordered keys",
}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " ").capitalize())


def font_sizes(main=FONT_SIZE_MAIN_PT):
    """plot_utils hierarchy: labels/titles/legend one point below main, ticks two."""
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
            "image.cmap": COLORMAP.name,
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
            "legend.loc": "center",
            "savefig.dpi": "figure",
            "savefig.pad_inches": 0.0,
            "savefig.transparent": True,
            "figure.constrained_layout.use": True,
            "figure.figsize": FIGURE_SIZE_ONECOL_IN,
            "grid.color": "#c0c0c0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.25,
            "grid.alpha": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            # Export quality, not appearance: embedded TrueType, editable SVG text.
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "regen-paper-v1",
            "axes.unicode_minus": False,
        }
    ):
        yield


def figure(rows=1, cols=1, *, height=2.6, title=None, **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=(TWOCOL, height), squeeze=False, **kwargs)
    if title:
        fig.suptitle(title, fontsize=FONT_SIZE_SUBLARGE_PT, fontweight="bold")
    return fig, axes


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", pad=8)
    ax.set_axisbelow(True)
