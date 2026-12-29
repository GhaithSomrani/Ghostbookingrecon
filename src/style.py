"""One palette for every chart and report the platform produces.

Warm graphite neutrals (a hotel ledger at night) and a single teal accent for the
thing that matters in each chart. Red is kept for critical drift only.
"""

INK = "#1d1c1a"
TEXT_2 = "#5d5a54"
MUTED = "#8f8b83"
HAIRLINE = "#e4e1db"
SURFACE = "#f7f6f3"
PAPER = "#fdfcfa"
NEUTRAL_SERIES = "#b9b4aa"
ACCENT = "#1f6b66"
ACCENT_SOFT = "#d6e6e3"
WARNING = "#a66a12"
CRITICAL = "#b2412f"
OK = "#3d7a4f"

FONT_STACK = "'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif"
MONO_STACK = "'IBM Plex Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"


def apply_matplotlib_style() -> None:
    """Set quiet axes, a muted grid and the palette for matplotlib figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "axes.edgecolor": HAIRLINE,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": HAIRLINE,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
            "legend.frameon": False,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
