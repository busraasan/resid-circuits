"""Colours, labels and rc settings shared by every region figure (taken from the paper's figure scripts)."""

import numpy as np

BLUE, GREY, ORANGE = "#2a78d6", "#a3a29d", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# task name -> (label, colour), in the paper's column order
TASKS = {
    "anaphor_gender_agreement": ("anaphor gender agr.", "#eb6834"),
    "det_noun_agreement_irregular": ("det–noun (irreg.)", "#1f9e89"),
    "det_noun_agreement_regular": ("det–noun (reg.)", "#c2417a"),
    "det_noun_agreement_with_adjective": ("det–adj–noun agr.", "#7a5cc7"),
    "hypernymy": ("hypernymy", "#b8860b"),
    "npi": ("NPI licensing", "#3d3d3d"),
    "subject_verb_agreement": ("subject–verb", "#8c564b"),
    "wug": ("wug (morphology)", "#6b8e23"),
    "animacy": ("animacy", "#d62839"),
    "quantifiers": ("quantifiers", "#e9a03b"),
    "binding": ("binding (Principle A)", "#17a398"),
    "emotion_fewshot": ("emotion inference", "#8338ec"),
    "norm_moral": ("moral norms", "#fb5607"),
    "norm_appropriate": ("social appropriateness", "#3a86a8"),
}
# colours for tasks the paper scripts never named, in order of first use
EXTRA_COLOURS = ["#9c6644", "#43aa8b", "#c9184a", "#6a4c93", "#bc6c25", "#577590", "#90be6d", "#f3722c"]

SHADE = (0.45, 0.72, 1.0)  # mix with white per size, smallest size lightest

RC = {
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
}
DPI = 300


def shade(colour, f):
    from matplotlib.colors import to_rgb  # here, not at import: importing matplotlib creates its config dir

    c = np.array(to_rgb(colour))
    return tuple(1 - f * (1 - c))


def task_styles(unit_sets):
    """{task:<prefix><name>: (label, colour)}, known tasks first in paper order, then the rest sorted."""
    names = {s: s.split("__", 1)[1] for s in unit_sets}
    order = list(TASKS)
    ranked = sorted(unit_sets, key=lambda s: (order.index(names[s]) if names[s] in TASKS else len(order), names[s]))
    extra = iter(EXTRA_COLOURS)
    return {s: TASKS.get(names[s]) or (names[s].replace("_", " "), next(extra)) for s in ranked}


def freeze_yticks(ax):
    """Fix the y ticks the locator picks now, under the active rc, so saving under other rc keeps them."""
    lo, hi = ax.get_ylim()
    ax.set_yticks([t for t in ax.get_yticks() if lo - 1e-9 <= t <= hi + 1e-9])
    ax.set_ylim(lo, hi)
