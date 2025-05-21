from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.patches import Rectangle, ConnectionPatch


def add_tail_highlight(
    ax: plt.Axes,
    frac: float,                       # 0‑1 or (0‑100] for percent
    *,
    x_scale: str | None = None,        # if None → ax.get_xscale()
    pad_frac: float = 0.03,            # shrink rectangle inwards a bit
    inset: bool = True,                # draw inset or only rectangle
    inset_loc: str = "upper right",
    inset_size: tuple[str, str] = ("50%", "45%"),            # leader lines
) -> tuple[plt.Axes | None, tuple[float, float, float, float]]:
    """
    Highlight the right‑most `frac` of the x‑axis on *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The host axis that already contains plotted lines.
    frac : float
        Fraction (0‑1) or percentage (0‑100) of the x‑axis to treat as the
        “tail” region.
    x_scale : {"linear","log",...} or None
        Axis scale.  If None, takes `ax.get_xscale()`.
    pad_frac : float
        Shrink the rectangle by this fraction of its width/height so it does
        not sit flush with the plot border.
    inset : bool
        If True, also create a zoomed‑in inset; otherwise only the rectangle.
    Returns
    -------
    inset_ax : matplotlib.axes.Axes | None
        The inset axis if *inset* is True, else None.
    """

    # ───────────────────────────────────────────────────────────── helper
    def tail_mask(x: np.ndarray, f: float, scale: str) -> np.ndarray:
        if scale == "linear":
            cut = x.max() - f * (x.max() - x.min())
            return x >= cut

        if scale == "log":
            pos = x > 0
            mask = np.zeros_like(x, dtype=bool)
            if pos.any():
                lx = np.log10(x[pos])
                l_cut = lx.max() - f * (lx.max() - lx.min())
                cut = 10 ** l_cut
                mask[pos] = x[pos] >= cut
            return mask

        # fallback
        cut = x.max() - f * (x.max() - x.min())
        return x >= cut
    # ───────────────────────────────────────────────────────────── main
    connect=True
    # normalise frac into 0‑1
    f = frac / 100 if frac > 1 else frac
    f = np.clip(f, 0.0, 1.0)
    if f == 0:
        return None

    scale = (x_scale or ax.get_xscale()).lower()

    # overall bounding box of all tails
    xmin, xmax = np.inf, -np.inf
    ymin, ymax = np.inf, -np.inf

    for line in ax.get_lines():
        x = np.asarray(line.get_xdata())
        y = np.asarray(line.get_ydata())
        keep = tail_mask(x, f, scale)
        if keep.any():
            xmin = min(xmin, x[keep].min())
            xmax = max(xmax, x[keep].max())
            ymin = min(ymin, y[keep].min())
            ymax = max(ymax, y[keep].max())

    if xmin == np.inf:           # nothing kept
        return None

    # pad the rectangle inward so its edges are visible
    x_pad = (xmax - xmin) * pad_frac
    y_pad = (ymax - ymin) * pad_frac
    x0, x1 = xmin + x_pad, xmax - x_pad
    y0, y1 = ymin + y_pad, ymax - y_pad

    if not inset:
        return None

    # create inset axis
    ax_ins = inset_axes(
        ax, width=inset_size[0], height=inset_size[1], loc=inset_loc
    )

    # re‑plot each curve inside the inset
    for line in ax.get_lines():
        x = np.asarray(line.get_xdata())
        y = np.asarray(line.get_ydata())
        keep = (x >= x0) & (x <= x1)
        if keep.any():
            ax_ins.plot(
                x[keep], y[keep],
                color=line.get_color(),
                linewidth=line.get_linewidth(),
                linestyle=line.get_linestyle(),
                alpha=line.get_alpha() if line.get_alpha() is not None else 1.0,
            )

    # inset formatting
    ax_ins.set_xlim(x0, x1)
    ax_ins.set_ylim(y0, y1)
    # ax_ins.set_xticks([]); ax_ins.set_yticks([])

    def _write(ax, ylo, yhi, fmt='%.2f', fontsize=10, xpad=0.03, inside=False):
        """Print two numbers inside *ax* at the left edge (axes coords)."""
        where = "left" if inside else "right"
        ax.text(xpad, 0, fmt % ylo, ha=where, va='bottom',
                transform=ax.transAxes, fontsize=fontsize)
        ax.text(xpad, 1, fmt % yhi, ha=where, va='top',
                transform=ax.transAxes, fontsize=fontsize)

    ax_ins.set_yticks([])
    _write(ax_ins, y0 + 0.2, y1 - 0.2)  

    for side in ["left", "right", "top", "bottom"]:
        ax_ins.spines[side].set_linewidth(1.0)
        ax_ins.spines[side].set_edgecolor("black")

    # label percentage
    ax_ins.text(
        0.5, - 0.08, f"last {f:.0%}",
        ha="center", va="top",
        transform=ax_ins.transAxes,
        fontsize=8, fontweight="bold",
    )

    return ax_ins, (x0, y0, x1, y1)


def dashed_rectangle(ax,
                     ax_ins,
                     x0,
                     y0,
                     x1,
                     y1,
                     rect_colour: str = "crimson",
                     rect_linestyle: str = "--",
                     rect_lw: float = 1.5):
    # # dashed rectangle
    rect = Rectangle(
        (x0, y0), x1 - x0, y1 - y0,
        edgecolor=rect_colour,
        facecolor="none",
        linestyle=rect_linestyle,
        linewidth=rect_lw,
        zorder=10,
    )
    ax.add_patch(rect)

    for (xA, yA), (xB, yB) in zip([(x0, y0), (x1, y0)], [(0, 0), (1, 1)]):
        con = ConnectionPatch(
            xyA=(xA, yA), coordsA=ax.transData,
            xyB=(xB, yB), coordsB=ax_ins.transAxes,
            linewidth=0.8, color='grey', linestyle='--',
        )
        ax.add_artist(con)