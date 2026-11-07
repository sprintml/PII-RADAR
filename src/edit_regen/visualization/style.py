"""Paper appearance: TeX-point sizes, the palette, the names figures print, and ``PaperStyle``."""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import BASELINE_STRATEGY, REFERENCE, TREATMENT  # noqa: E402

TEX_PT_PER_IN = 72.27
FONT_SIZE_MAIN_PT = 9.0  # axis labels and legends are one point smaller, ticks two
LINE_WIDTH_PT = 1.25
MARKER_SIZE_PT = 5
COLORS = ("#139FCD", "#FFD166", "#CE123E", "#052B38", "#06EFB1", "#8B4513", "#4B0082", "#B0C4DE")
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
LAYER_COLORS = {TREATMENT: "#0072B2", REFERENCE: "#D55E00"}
REFERENCE_COLOR = "0.6"
# The unscrubbed level, drawn dashed wherever a figure has one.
BASELINE_LINE = dict(color="0.55", linewidth=0.8, linestyle=(0, (4, 3)))
LABELS = {
    **PII_LABELS,
    BASELINE_STRATEGY: "No scrubbing",
    TREATMENT: "Treatment",
    REFERENCE: "Reference",
    "openpipe": "OpenPipe Mask",
    "openpipe_regen": "OpenPipe Rewrite",
    "piiranha": "PIIRanha",
    "presidio": "Presidio",
    "privacy_filter": "Privacy filter",
    "privasis": "Privasis Cleaner",
    "privasis_cleaner_4b": "Privasis Cleaner 4B",
    "anonymizer_4b": "Anonymizer 4B",
}
# Every figure's rc; PaperStyle adds its sizes on top.
RC = {
    "axes.prop_cycle": matplotlib.cycler(color=COLORS),
    "patch.linewidth": LINE_WIDTH_PT,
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


def label(value, style=None):
    """A value's name in a figure: the style's, then ``LABELS``, then any ReGen revision as ours."""
    value = str(value)
    if value.startswith("regen_"):
        default = "PII-RADAR (detection+masking)" if value.endswith("_masked") else "PII-RADAR"
    else:
        default = LABELS.get(value, value)
    return (style.labels if style else {}).get(value, default)


def pii_order(types):
    """The PII types present, in ``PII_ORDER`` and then by name: a type's place is its colour and marker."""
    present = set(types)
    known = [pii for pii in PII_ORDER if pii in present]
    return known + sorted(present - set(known))


@dataclass(frozen=True)
class PaperStyle:
    """Appearance of one figure; widths and heights are native, never cropped."""

    width_pt: float = 230
    height_in: float = 2.4
    font_size: float = FONT_SIZE_MAIN_PT  # labels and legend one point smaller, ticks two
    label_size: float | None = None  # the axis labels alone; None keeps them at font_size - 1
    legend_size: float | None = None  # the legend alone; None keeps it at font_size - 1
    marker_size: float = MARKER_SIZE_PT
    linewidth: float = LINE_WIDTH_PT
    dpi: int = 120
    legend: bool | str = True  # True above the figure, "inside" in the panel's empty corner, "right" beside it
    legend_columns: int | None = None  # None: as many as fit on one row above, one column inside
    yscale: str = "linear"  # "log" for a ratio whose distances are multiplicative
    # "series": one colour per PII type, a reference layer in open grey behind;
    # "layer": one colour per layer, the PII types told apart by marker shape.
    color_by: str = "series"
    colors: dict = field(default_factory=dict)  # PII type, layer or method -> colour
    labels: dict = field(default_factory=dict)  # PII type, layer or strategy -> legend text

    def __post_init__(self):
        sizes = (self.width_pt, self.height_in, self.font_size, self.marker_size, self.linewidth)
        optional = [size for size in (self.label_size, self.legend_size) if size is not None]
        if min(sizes) <= 0 or self.dpi < 72 or any(size <= 0 for size in optional):
            raise ValueError("Positive sizes and dpi >= 72 are required")
        columns = self.legend_columns
        if columns is not None and (int(columns) != columns or columns < 1):
            raise ValueError("legend_columns must be a positive integer")
        if self.legend not in (True, False, "inside", "right"):
            raise ValueError('legend must be true, false, "inside" or "right"')
        if self.color_by not in ("series", "layer"):
            raise ValueError("color_by must be series or layer")
        if self.yscale not in ("linear", "log"):
            raise ValueError("yscale must be linear or log")

    def rc(self):
        """The rc context a figure is drawn and saved in: ``RC`` at this style's sizes."""
        main = self.font_size
        sizes = {
            "font.size": main,
            "axes.titlesize": main - 1,
            # One size for both axis labels: Matplotlib keeps no separate x/y label size.
            "axes.labelsize": self.label_size or main - 1,
            "legend.fontsize": self.legend_size or main - 1,
            "xtick.labelsize": main - 2,
            "ytick.labelsize": main - 2,
        }
        return matplotlib.rc_context(
            {
                **RC,
                **sizes,
                "figure.dpi": self.dpi,
                "lines.linewidth": self.linewidth,
                "lines.markersize": self.marker_size,
            }
        )

    def figure(self, columns=1):
        """A constrained figure of ``columns`` panels in one row, at this style's native size."""
        fig, axes = plt.subplots(
            1,
            columns,
            squeeze=False,
            figsize=(self.width_pt / TEX_PT_PER_IN, self.height_in),
            dpi=self.dpi,
            layout="constrained",
        )
        return fig, list(axes[0])
