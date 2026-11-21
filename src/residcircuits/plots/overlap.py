"""Overlap bars (langloc vs each task, one panel per size) and the all-pairs chord with unique wedges."""

import numpy as np
import pandas as pd

from residcircuits.overlap import LANGLOC, NULL
from residcircuits.plots.style import BLUE, DPI, GREY, GRID, INK, INK2, TASKS
from residcircuits.stats import ci95

RC = {"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2,
      "ytick.color": INK2, "savefig.dpi": DPI}


def _stars(v: float) -> str:
    return "***" if v < .001 else "**" if v < .01 else "*" if v < .05 else ""


def draw_bars(frac: pd.DataFrame, tests: pd.DataFrame, tasks: list[str], per_task_models: dict[str, int],
              n_models: int, n_tests: int, bh: bool):
    """-> matplotlib Figure. frac: overlap.fractions; tests: overlap.tests over the same sizes."""
    import matplotlib.pyplot as plt  # here, not at import: pyplot writes a font cache

    cols = list(tasks) + [NULL]
    colour = {t: TASKS[t][1] for t in tasks} | {NULL: GREY}
    label = {t: TASKS[t][0] + (f"\n(n={per_task_models[t]})" if per_task_models[t] < n_models else "")
             for t in tasks} | {NULL: "random\n(chance)"}
    level = {(s, p): (q if bh else pv) for s, p, pv, q, _ in tests.itertuples(index=False)}
    pcts = list(frac.pct.unique())
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, -(-len(pcts) // 2), figsize=(10.5, 6.6), squeeze=False)
        axes = axes.ravel()
        for ax, pct in zip(axes, pcts):
            sub = frac[frac.pct == pct]
            per_model = sub.drop_duplicates("model")
            chance = (per_model.k / per_model.units).mean() * 100
            tops = []
            for xi, c in enumerate(cols):
                v = sub[sub.unit_set == c].fraction.values * 100
                m = v.mean()
                ax.bar(xi, m, .74, color=colour[c], hatch="////" if c == NULL else None, edgecolor="white", lw=.8,
                       zorder=3)
                ax.errorbar(xi, m, yerr=ci95(v), color=INK2, elinewidth=1, capsize=2, zorder=5)
                ax.scatter(xi + np.linspace(-.18, .18, len(v)), v, s=7, color=INK, alpha=.45, lw=0, zorder=4)
                tops.append(max(v.max(), m + np.nan_to_num(ci95(v))))
            ax.axhline(chance, color=INK2, ls="--", lw=.8, zorder=2)
            ymax = ax.get_ylim()[1]
            for xi, c in enumerate(tasks):
                if star := _stars(level.get((c, pct), np.nan)):
                    ax.text(xi, tops[xi] + .02 * ymax, star, ha="center", va="bottom", fontsize=11,
                            fontweight="bold", color=INK, zorder=6)
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels([label[c] for c in cols], fontsize=7.5, rotation=35, ha="right")
            ax.set_ylabel("overlap with langloc  (% of k)")
            ax.set_ylim(0, ymax * 1.12)
            ax.yaxis.grid(True, color=GRID, lw=.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(f"{pct:g}% of units   (k≈{int(per_model.k.mean())}, chance={chance:.3g}%)", fontsize=10,
                         fontweight="bold")
        for ax in axes[len(pcts):]:
            ax.axis("off")
        test = f"BH-FDR q < .05 / .01 / .001 ({n_tests} tests)" if bh else "p < .05 / .01 / .001 (uncorrected)"
        fig.suptitle("Residual-stream unit overlap: langloc vs each task circuit" + (" (BH-FDR corrected)" * bh),
                     fontsize=12, fontweight="bold")
        fig.text(.01, -.01,
                 f"Bar = |langloc(top-k) ∩ task(top-k)| / k, mean over {n_models} LLMs (dots = LLMs, error bar = "
                 "95% CI).\nDashed line / grey bar = chance (langloc ∩ random size-k set, 10 seeds).\n"
                 f"* / ** / *** = task overlap > its random baseline, paired t across LLMs, {test}.\n"
                 f"n = LLMs with a task circuit (passed the ≥60% accuracy filter); unlabelled tasks use all "
                 f"{n_models}.", fontsize=7.5, color=INK2, va="top")
        fig.tight_layout(rect=(0, 0, 1, .97))
    return fig


def draw_chord(shares: pd.DataFrame, sets: list[str], pct: float, k_range: tuple[int, int], n_models: int):
    """-> matplotlib Figure. shares: overlap.shares at pct. Each set gets an equal arc split into a pale unique
    part and a solid shared part; ribbon width = pairwise overlap, coloured by the partner with more overlap."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch, Wedge
    from matplotlib.path import Path as MPath

    n = len(sets)
    idx = {s: i for i, s in enumerate(sets)}
    m = np.zeros((n, n))
    for a, b, v in shares[shares.measure == "pairwise"][["unit_set", "partner", "percent"]].itertuples(index=False):
        m[idx[a], idx[b]] = m[idx[b], idx[a]] = v
    uniq = shares[shares.measure == "unique"].set_index("unit_set").percent.reindex(sets).values
    colour = [BLUE if s == LANGLOC else TASKS[s][1] for s in sets]
    label = [LANGLOC if s == LANGLOC else TASKS[s][0] for s in sets]
    strength = m.sum(1)

    gap = np.radians(3.5)
    span = (2 * np.pi - gap * n) / n
    starts = -np.pi / 2 + gap / 2 + np.arange(n) * (span + gap)  # from the top, counter-clockwise
    arcs = [(a, a + span) for a in starts]
    sub, uniq_end = {}, {}
    for i, (a0, a1) in enumerate(arcs):
        uw = span * uniq[i] / 100
        uniq_end[i] = cur = a0 + uw
        for j in range(n):
            if m[i, j] > 0:
                dw = (span - uw) * m[i, j] / strength[i]
                sub[(i, j)] = (cur, cur + dw)
                cur += dw

    def pt(r, a):
        return r * np.cos(a), r * np.sin(a)

    def arc(r, a0, a1, k=24):
        return [pt(r, a) for a in np.linspace(a0, a1, k)]

    with plt.rc_context({"font.family": "DejaVu Sans", "savefig.dpi": DPI}):
        fig, ax = plt.subplots(figsize=(9.2, 8.0))
        ax.set_aspect("equal")
        ax.axis("off")
        pairs = sorted(((i, j) for i in range(n) for j in range(i + 1, n) if m[i, j] > 0), key=lambda ij: m[ij])
        for i, j in pairs:  # thinnest first, so the thickest ribbons sit on top
            (ai0, ai1), (aj0, aj1) = sub[(i, j)], sub[(j, i)]
            a, b = arc(1, ai0, ai1), arc(1, aj0, aj1)
            verts = a + [pt(.12, (ai1 + aj0) / 2), pt(1, aj0)] + b + [pt(.12, (aj1 + ai0) / 2), pt(1, ai0)]
            codes = [MPath.MOVETO] + [MPath.LINETO] * (len(a) - 1) + [MPath.CURVE3] * 2 + \
                [MPath.LINETO] * len(b) + [MPath.CURVE3] * 2
            c = colour[i if strength[i] >= strength[j] else j]
            ax.add_patch(PathPatch(MPath(verts, codes), facecolor=c, edgecolor="none", alpha=.52, zorder=2))
        for i, (a0, a1) in enumerate(arcs):
            for lo, hi, alpha in ((a0, uniq_end[i], .28), (uniq_end[i], a1, 1)):
                ax.add_patch(Wedge((0, 0), 1.045, np.degrees(lo), np.degrees(hi), width=.055, facecolor=colour[i],
                                   alpha=alpha, edgecolor="white", lw=.8, zorder=4))
            am = (a0 + a1) / 2
            rot = np.degrees(am)
            right = 90 < rot % 360 < 270
            ax.text(*pt(1.10, am), f"{label[i]}\n{uniq[i]:.0f}% unique", rotation=rot + 180 * right,
                    rotation_mode="anchor", ha="right" if right else "left", va="center", fontsize=8, color=INK,
                    fontweight="bold")
        lines = [("Residual-stream unit overlap:", True), ("langloc + task circuits", True),
                 (f"at {pct:g}% of units  (k≈{k_range[0]}–{k_range[1]})", False), ("", False),
                 ("equal arcs = each set's top-k", False), ("pale = unique (unshared)", False),
                 ("solid = shared", False), ("ribbon = pairwise overlap", False),
                 (f"mean over {n_models} LLMs", False)]
        y = 1.0
        for txt, bold in lines:
            ax.text(-0.02, y, txt, transform=ax.transAxes, ha="left", va="top", fontsize=10.5 if bold else 8.5,
                    fontweight="bold" if bold else "normal", color=INK)
            y -= .040 if bold else .032
        ax.set_xlim(-2.25, 2.0)
        ax.set_ylim(-1.5, 1.6)
    return fig
