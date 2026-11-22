"""Region grid: one panel per region in a 3x3 grid, unit sets left to right, sizes as light-to-dark shades.

Bars are the mean r over models, error bars the 95% CI, and a star marks a set that beats random units.
The last grid slot holds the legends. A y axis that extends below zero (a difference of r) draws a zero line and
puts the star of a negative bar below it.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from residcircuits.plots.style import DPI, GRID, INK2, RC, SHADE, freeze_yticks, shade
from residcircuits.stats import ci95


@dataclass(frozen=True)
class Item:
    unit_set: str
    label: str
    colour: str
    hatch: str | None = None


# y axes: (lowest bar end, highest bar end) -> (bottom, top, ticks or None, star pad)
def fixed_04(ymin, ymax):
    return 0, 0.4, np.arange(0, 0.41, 0.1), 0.003


def step_05(ymin, ymax):
    top = np.ceil(ymax / 0.05) * 0.05
    return 0, top, np.arange(0, top + 1e-9, 0.05 if top <= 0.2 else 0.1), 0.003


def step_02(ymin, ymax):
    top = np.ceil(ymax / 0.02) * 0.02 + 0.01
    return 0, top, None, top * 0.01


def signed(ymin, ymax):
    """Both signs, zero included, with room for a star beyond each bar end."""
    lo, hi = min(ymin, 0), max(ymax, 0)
    room = (hi - lo) * 0.08
    return lo - room, hi + room, None, (hi - lo) * 0.01


GAP = 0.3  # between unit sets, in bar widths


def draw(cells: pd.DataFrame, stars: pd.DataFrame, items: list[Item], regions: list[tuple[str, str]],
         pcts: tuple[float, ...], y_axis, ylabel: str, figsize: tuple[float, float], legend_y: tuple[float, float],
         note: str | None = None):
    """-> matplotlib Figure. cells: DataFrame[model, unit_set, region, pct, r]; stars: [region, pct, unit_set, star]
    (stats.star_table output). note: a footnote under the grid."""
    import matplotlib.pyplot as plt  # here, not at import: pyplot writes a font cache
    from matplotlib.patches import Patch

    values = {k: g.r.dropna().to_numpy() for k, g in cells.groupby(["region", "pct", "unit_set"])}
    starred = {k for k, s in stars.set_index(["region", "pct", "unit_set"]).star.items() if s}
    shown = [v for (g, p, s), v in values.items()
             if g in dict(regions) and p in pcts and s in {i.unit_set for i in items}]
    ends = [(v.mean() - ci95(v), v.mean() + ci95(v)) for v in shown]
    bottom, top, ticks, pad = y_axis(np.nanmin([lo for lo, _ in ends]), np.nanmax([hi for _, hi in ends]))
    n_s, n_i = len(pcts), len(items)
    with plt.rc_context(RC | {"savefig.dpi": DPI}):
        fig, axes = plt.subplots(3, 3, figsize=figsize, sharey=True)
        axes = axes.ravel()
        for ai, (region, title) in enumerate(regions):
            ax = axes[ai]
            for bi, it in enumerate(items):
                for si, pct in enumerate(pcts):
                    v = values[(region, pct, it.unit_set)]
                    pos, m, ci = bi * (n_s + GAP) + si, v.mean(), ci95(v)
                    ax.bar(pos, m, .96, color=shade(it.colour, SHADE[si]), hatch=it.hatch, edgecolor="white",
                           lw=.4, zorder=3)
                    ax.errorbar(pos, m, yerr=ci, color=INK2, elinewidth=.5, capsize=0, zorder=5)
                    if (region, pct, it.unit_set) in starred:
                        down = bottom < 0 and m < 0
                        ax.text(pos, m - ci - pad if down else m + ci + pad, "*", ha="center",
                                va="top" if down else "bottom", fontsize=8, fontweight="bold", color=it.colour,
                                zorder=6)
            ax.set_xticks([bi * (n_s + GAP) + (n_s - 1) / 2 for bi in range(n_i)])
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-.8, n_i * (n_s + GAP) - GAP - .2)
            ax.set_ylim(bottom, top)
            if bottom < 0:
                ax.axhline(0, color=INK2, lw=.6, zorder=4)
            if ticks is not None:
                ax.set_yticks(ticks)
            ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)
            ax.yaxis.grid(True, color=GRID, lw=.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if ai % 3 == 0:
                ax.set_ylabel(ylabel)
        for ax in axes[len(regions):]:
            ax.axis("off")
        h1 = [Patch(facecolor=it.colour, hatch=it.hatch, edgecolor="white", label=it.label) for it in items]
        h2 = [Patch(facecolor=shade(INK2, f), edgecolor="white", label=f"{p:g}%") for p, f in zip(pcts, SHADE)]
        common = dict(loc="upper left", bbox_transform=axes[-1].transAxes, frameon=False, fontsize=6.5,
                      title_fontsize=7, alignment="left", handlelength=1.3, columnspacing=.8)
        fig.legend(handles=h1, bbox_to_anchor=(-.02, legend_y[0]), title="Unit set (left → right)", labelspacing=.25,
                   ncol=2, **common)
        fig.legend(handles=h2, bbox_to_anchor=(-.02, legend_y[1]), title="Size (light → dark)", ncol=3, **common)
        fig.tight_layout(h_pad=.5, w_pad=.4)
        freeze_yticks(axes[0])
        if note:
            fig.text(.01, -.01, note, ha="left", va="top", fontsize=6, color=INK2, wrap=True)
    return fig
