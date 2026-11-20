"""LanA language-network parcels (Lipkin, Tuckute et al. 2022) projected from fsaverage onto a Moth subject's voxels."""

from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix, vstack

# Left hemisphere only: language is left-lateralized by convention.
LANA_HEMISPHERE = "lh"
LANA_PARCEL_IDS = {
    "IFGorb_Lana": 1,
    "IFG_Lana": 2,
    "MFG_Lana": 3,
    "AntTemp_Lana": 4,
    "PostTemp_Lana": 6,
    "SupPrecuneus_Lana": 8,
    "MedialFrontal_Lana": 9,
}
FSAVERAGE_VERTICES_PER_HEMI = 163842

_MGH_HEADER_BYTES = 284
_MGH_DTYPES = {0: ">u1", 1: ">i4", 3: ">f4", 4: ">i2"}


def read_mgh(path: Path) -> np.ndarray:
    """Flat data of an uncompressed FreeSurfer .mgh volume (width*height*depth*frames values)."""
    raw = Path(path).read_bytes()
    version, width, height, depth, frames, kind = np.frombuffer(raw[:24], ">i4")
    if version != 1 or kind not in _MGH_DTYPES:
        raise ValueError(f"{path}: unsupported mgh header (version={version}, type={kind})")
    n = int(width) * int(height) * int(depth) * int(frames)
    return np.frombuffer(raw, _MGH_DTYPES[int(kind)], count=n, offset=_MGH_HEADER_BYTES)


def _csr(f: h5py.File, prefix: str) -> csr_matrix:
    shape = tuple(int(x) for x in f[f"{prefix}_shape"][()])
    return csr_matrix((f[f"{prefix}_data"][()], f[f"{prefix}_indices"][()], f[f"{prefix}_indptr"][()]), shape=shape)


def vertex_to_voxel(mapper_path: Path) -> csr_matrix:
    """(lh+rh fsaverage vertices, n_vox) sparse map.

    Subject 04's mapper stores the map as two per-hemisphere matrices; they are row-stacked [lh; rh],
    the vertex order every other subject's combined matrix uses.
    """
    with h5py.File(mapper_path, "r") as f:
        if "voxel_to_fsaverage_shape" in f:
            m = _csr(f, "voxel_to_fsaverage")
        else:
            m = vstack([_csr(f, "vox_to_fsavg_left"), _csr(f, "vox_to_fsavg_right")]).tocsr()
        n_vox = int(f["voxel_to_flatmap_shape"][()][1])
    if m.shape[1] != n_vox:
        raise ValueError(f"{mapper_path}: fsaverage map has {m.shape[1]} voxels, flatmap has {n_vox}")
    return m


def lana_masks(moth_data: Path, subject: str) -> dict[str, np.ndarray]:
    """LanA parcel name -> boolean voxel mask of `subject`: a voxel is in a parcel if any parcel vertex maps to it."""
    v2v = vertex_to_voxel(moth_data / "mappers" / f"subject{subject}_mappers.hdf")
    offset = 0 if LANA_HEMISPHERE == "lh" else FSAVERAGE_VERTICES_PER_HEMI
    masks = {}
    for name, roi_id in LANA_PARCEL_IDS.items():
        parcel = read_mgh(moth_data / "lana_parcels" / "separateROIs" / f"{LANA_HEMISPHERE}_roi_{roi_id}.mgh")
        vertices = offset + np.flatnonzero(parcel != 0)
        masks[name] = np.asarray((v2v[vertices, :] != 0).sum(axis=0)).ravel() > 0
    return masks
