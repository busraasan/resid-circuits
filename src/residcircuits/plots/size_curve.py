"""Size curve: r of a unit set minus random units, against unit-set size, one line per set.

The band is the 95% CI of the difference across models; a filled marker and a star mark a set that beats random.
"""

import numpy as np
import pandas as pd

from residcircuits.plots.style import DPI, GRID, INK, INK2, RC, freeze_yticks
from residcircuits.stats import RANDOM, ci95


def draw(cells: pd.DataFrame, stars: pd.DataFrame, lines: list[tuple[str, str, str]], region: str,
         pcts: tuple[float, ...], title: str, note: str):
    """-> matplotlib Figure. lines: [(unit_set, label, colour)]."""
    import matplotlib.pyplot as plt  # here, not at import: pyplot writes a font cache

    t = cells[cells.region == region].set_index(["pct", "model", "unit_set"]).r.unstack()
    starred = {(p, s) for p, s, x in stars[stars.region == region][["pct", "unit_set", "star"]].itertuples(index=False)
               if x}
    xs = np.arange(len(pcts))
    rc = RC | {"font.size": 9, "axes.labelsize": "medium", "xtick.labelsize": "medium", "ytick.labelsize": "medium",
               "axes.labelcolor": INK, "axes.linewidth": .8, "savefig.dpi": DPI}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(3.6, 3.2), layout="constrained")
        for s, label, colour in lines:
            m, c = [], []
            for pct in pcts:
                y = t.loc[pct]
                d = (y[s] - y[RANDOM])[y[s].notna()]
                m.append(d.mean())
                c.append(ci95(d))
            m, c = np.array(m), np.array(c)
            sig = np.array([(p, s) in starred for p in pcts])
            ax.fill_between(xs, m - c, m + c, color=colour, alpha=.14, lw=0, zorder=2)
            ax.plot(xs, m, color=colour, lw=2, zorder=3, label=label)
            ax.scatter(xs[sig], m[sig], s=26, color=colour, zorder=4, edgecolor="white", linewidth=1)
            ax.scatter(xs[~sig], m[~sig], s=22, facecolor="white", edgecolor=colour, linewidth=1.3, zorder=4)
            for xi in np.where(sig)[0]:
                ax.annotate("*", (xs[xi], m[xi]), xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=10, fontweight="bold", color=colour, zorder=6)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{p:g}" for p in pcts], fontsize=7.5, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_xlabel("% of units selected")
        ax.set_ylabel("Δr vs random units")
        ax.yaxis.grid(True, color=GRID, lw=.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=10)
        handles = [plt.Line2D([], [], color=col, lw=2, marker="o", ms=5, mec="white") for _, _, col in lines]
        fig.legend(handles, [lab for _, lab, _ in lines], loc="lower center", ncol=1, frameon=False,
                   bbox_to_anchor=(.5, 1.0), fontsize=9)
        fig.text(.5, -.01, note, ha="center", va="top", fontsize=7.5, color=INK2, wrap=True)
        freeze_yticks(ax)
    return fig
