"""Moth (Deniz et al. 2019 reading) brain targets: LanA ROI means per subject group, and per-subject LanA voxels.

Each story's response is z-scored per voxel, its 5 trailing silence TRs are cut, and after that its first and last
10 TRs are dropped. Stories 01-10 only (the LOSO folds); `story_of` gives each kept TR's story.
"""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from residcircuits.data.parcels import LANA_PARCEL_IDS, lana_masks
from residcircuits.paths import Paths

STORIES = tuple(f"{i:02d}" for i in range(1, 11))
TRAILING_SILENCE_TRS = 5  # per the data README, each run has 5 more TRs than its transcript
EDGE_TRS = 10
GROUPS = {"A": ("01", "02", "03", "05", "07"), "B": ("04", "06", "08", "09")}
SUBJECTS = GROUPS["A"] + GROUPS["B"]
LANA_ROIS = tuple(LANA_PARCEL_IDS)  # a voxel in two parcels is labelled with the first
CORE = LANA_ROIS[:5]  # fronto-temporal core; their mean is the `lang_netw` ROI target
ROI_TARGETS = ("lang_netw",) + LANA_ROIS


@dataclass(frozen=True)
class MothROITargets:
    Y: dict[str, np.ndarray]  # group "A"/"B" -> (n_TR, n_roi), mean over the group's subjects
    rois: tuple[str, ...]
    story_of: np.ndarray  # (n_TR,) story id of each TR
    n_keep: dict[str, int]  # story id -> TRs kept before the edge trim


@dataclass(frozen=True)
class MothVoxelTargets:
    subject: str
    Y: np.ndarray  # (n_TR, n_vox) float32, z-scored per voxel
    labels: np.ndarray  # (n_vox,) LanA ROI name
    n_keep: dict[str, int]


def _fmri_path(moth_data: Path, subject: str) -> Path:
    return moth_data / "responses" / "reading" / f"subject{subject}_reading_fmri_data_trn.hdf"


def story_lengths(moth_data: Path) -> dict[str, int]:
    """TRs kept per story. Read from subject 01's file; every subject shares one timeline."""
    with h5py.File(_fmri_path(moth_data, "01"), "r") as f:
        return {sid: f[f"story_{sid}"].shape[-2] - TRAILING_SILENCE_TRS for sid in STORIES}


def _responses(moth_data: Path, subject: str, n_keep: dict[str, int], voxels: np.ndarray) -> np.ndarray:
    """(n_TR, len(voxels)): per-story z-scored responses, edge TRs dropped, stories concatenated."""
    out = []
    with h5py.File(_fmri_path(moth_data, subject), "r") as f:
        for sid in STORIES:
            data = f[f"story_{sid}"][()]
            if data.ndim == 3:  # subjects 04, 06 and 09 store (1, time, voxels)
                data = data[0]
            if data.shape[0] < n_keep[sid]:
                raise ValueError(f"subject{subject} story_{sid}: {data.shape[0]} TRs, need {n_keep[sid]}")
            chunk = data[: n_keep[sid]]
            # Reduce over every voxel, then select: numpy's axis-0 sum order depends on the array width,
            # and the reference statistics come from the full-width array.
            mean, std = np.mean(chunk, axis=0)[voxels], np.std(chunk, axis=0)[voxels]
            std = np.where(std == 0, 1.0, std)  # a constant voxel is all zeros after centring
            out.append((chunk[EDGE_TRS:-EDGE_TRS, voxels] - mean) / std)
    return np.concatenate(out)


def _z(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-8)


def _subject_rois(moth_data: Path, subject: str, n_keep: dict[str, int]) -> np.ndarray:
    """(n_TR, len(ROI_TARGETS)): z-scored voxel mean of each LanA parcel, plus the core mean."""
    masks = lana_masks(moth_data, subject)
    union = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    R = _responses(moth_data, subject, n_keep, union)
    cols = {name: R[:, m[union]].mean(1) for name, m in masks.items()}
    cols["lang_netw"] = np.mean([_z(cols[r]) for r in CORE], 0)
    return np.stack([_z(cols[r]) for r in ROI_TARGETS], 1)


def load_moth_roi_targets(paths: Paths) -> MothROITargets:
    n_keep = story_lengths(paths.moth_data)
    per = {s: _subject_rois(paths.moth_data, s, n_keep) for s in SUBJECTS}
    return MothROITargets(
        Y={g: np.mean([per[s] for s in subjects], 0) for g, subjects in GROUPS.items()},
        rois=ROI_TARGETS,
        story_of=np.concatenate([[sid] * (n_keep[sid] - 2 * EDGE_TRS) for sid in STORIES]),
        n_keep=n_keep,
    )


def voxel_labels(moth_data: Path, subject: str) -> tuple[np.ndarray, np.ndarray]:
    """(voxel indices in any LanA parcel, their parcel name). A voxel in two parcels takes the first in LANA_ROIS."""
    masks = lana_masks(moth_data, subject)
    label = np.full(len(masks[LANA_ROIS[0]]), "", dtype=object)
    for name in reversed(LANA_ROIS):
        label[masks[name]] = name
    voxels = np.flatnonzero(label != "")
    return voxels, label[voxels].astype(str)


def load_moth_voxel_targets(paths: Paths, subject: str) -> MothVoxelTargets:
    n_keep = story_lengths(paths.moth_data)
    voxels, labels = voxel_labels(paths.moth_data, subject)
    Y = _responses(paths.moth_data, subject, n_keep, voxels)
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-8)
    return MothVoxelTargets(subject=subject, Y=Y.astype(np.float32), labels=labels, n_keep=n_keep)
