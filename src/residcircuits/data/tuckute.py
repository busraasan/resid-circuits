"""Tuckute et al. (2024) brain targets: cond-B ROI responses per sentence, as group means or per participant."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from residcircuits.config import Aggregation
from residcircuits.paths import Paths

GROUPS = {"A": (848, 853, 865, 875, 876), "B": (797, 841, 880, 837, 856)}  # A = Brain-Score's train participants
UIDS = GROUPS["A"] + GROUPS["B"]
CORE_ROIS = (
    "lang_LH_netw", "lang_LH_IFGorb", "lang_LH_IFG", "lang_LH_MFG", "lang_LH_AntTemp", "lang_LH_PostTemp",
    "lang_LH_AngG", "md_LH_netw", "md_LH_PrecentralAprecG", "md_LH_PrecentralBIFGop", "md_LH_postParietal",
)
# Per participant without AngG: one participant has no AngG fROI. Pass rois=("lang_LH_AngG",) for that ROI alone.
PERSUBJ_ROIS = tuple(r for r in CORE_ROIS if r != "lang_LH_AngG")
WHOLEBRAIN = "wholebrain_mean"  # one pooled target: the per-item mean over every anatglasser parcel
GLASSER_PREFIX = "anatglasser_"


@dataclass(frozen=True)
class TuckuteTargets:
    Y: np.ndarray  # (n_items, n_targets)
    columns: tuple[tuple[str, str], ...]  # (group "A"/"B" or participant UID, roi), one per Y column
    item_ids: np.ndarray  # (n_items,) sentence of each Y row


def _read_cond_b(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv, usecols=["roi", "cond", "target_UID", "item_id", "response_target"])
    return df[df.cond == "B"]


def _pivot(df: pd.DataFrame, item_ids: np.ndarray, rois) -> np.ndarray:
    piv = df.pivot_table(index="item_id", columns="roi", values="response_target", aggfunc="mean")
    return piv.reindex(index=item_ids, columns=list(rois)).values


def _group_means(df: pd.DataFrame, item_ids: np.ndarray, rois: tuple[str, ...]) -> TuckuteTargets:
    named = [r for r in rois if r != WHOLEBRAIN]
    blocks = []
    for uids in GROUPS.values():
        sub = df[df.target_UID.isin(uids)]
        by_roi = dict(zip(named, _pivot(sub[sub.roi.isin(named)], item_ids, named).T))
        if WHOLEBRAIN in rois:
            glasser = sub[sub.roi.str.startswith(GLASSER_PREFIX)]
            by_roi[WHOLEBRAIN] = glasser.groupby("item_id").response_target.mean().reindex(item_ids).values
        blocks.append(np.stack([by_roi[r] for r in rois], 1))
    Y = np.concatenate(blocks, 1)
    if not np.isfinite(Y).all():
        raise ValueError(f"group targets have {int((~np.isfinite(Y)).sum())} missing values")
    return TuckuteTargets(Y=Y, columns=tuple((g, r) for g in GROUPS for r in rois), item_ids=np.asarray(item_ids))


def _per_subject(df: pd.DataFrame, item_ids: np.ndarray, rois: tuple[str, ...]) -> TuckuteTargets:
    """One column per (participant, roi). Participants missing a requested ROI are dropped, then items missing
    for any remaining participant."""
    df = df[df.roi.isin(rois)]
    present = df.groupby("target_UID").roi.nunique()
    uids = [u for u in UIDS if present.get(u, 0) == len(rois)]
    Y = np.concatenate([_pivot(df[df.target_UID == u], item_ids, rois) for u in uids], 1)
    common = np.isfinite(Y).all(1)
    return TuckuteTargets(
        Y=Y[common],
        columns=tuple((str(u), r) for u in uids for r in rois),
        item_ids=np.asarray(item_ids)[common],
    )


def wholebrain_rois(df: pd.DataFrame) -> tuple[str, ...]:
    """Every lang_LH_* fROI in the data, then the pooled whole-brain target."""
    return tuple(r for r in sorted(df.roi.unique()) if r.startswith("lang_LH_")) + (WHOLEBRAIN,)


def load_tuckute_targets(
    paths: Paths, item_ids: np.ndarray, aggregation: Aggregation, rois: tuple[str, ...] | None = None
) -> TuckuteTargets:
    """Targets for the sentences `item_ids`, in that order (persubj keeps only items every participant has).

    group: A/B means over CORE_ROIS. wholebrain: A/B means over wholebrain_rois(). persubj: PERSUBJ_ROIS per participant.
    """
    df = _read_cond_b(paths.tuckute_allroi_csv)
    if aggregation is Aggregation.persubj:
        return _per_subject(df, item_ids, tuple(rois or PERSUBJ_ROIS))
    if rois is None:
        rois = CORE_ROIS if aggregation is Aggregation.group else wholebrain_rois(df)
    return _group_means(df, item_ids, tuple(rois))
