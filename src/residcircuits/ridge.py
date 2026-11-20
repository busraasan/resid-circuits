"""Kernel ridge regression scored by the Pearson r of out-of-fold predictions, one r per target.

Both estimators fit in the dual (n_train x n_train kernel), standardize features on each outer training fold, and
fit an unpenalized intercept with the lift: the constant direction is moved to the top eigenvalue and given zero
weight. They differ only in how the alpha of each target is chosen:

- `cv_r` (Tuckute): efficient leave-one-out (GCV) on the training fold, as sklearn RidgeCV(alpha_per_target=True).
- `loso_cv_r` (Moth): inner leave-one-story-out on the training stories, because TR-level LOO is anti-conservative
  for autocorrelated fMRI. Features are clipped to +-CLIP training SD after standardizing. The inner fits re-centre
  their kernels; the outer fit does not, so where clipping acts its intercept is close to, not exactly, unpenalized.
  This is the reference behaviour, kept so the results reproduce.
"""

import numpy as np
import torch

ALPHAS = np.logspace(-3, 7, 21)
CLIP = 5.0  # Moth: isolated massive-activation spikes (e.g. Llama-2 dims) are clipped to +-5 train SD


def kfold(n: int, n_splits: int = 10, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(train, test)] equal to sklearn KFold(n_splits, shuffle=True, random_state=seed).split(range(n))."""
    perm = np.arange(n)
    np.random.RandomState(seed).shuffle(perm)
    sizes = np.full(n_splits, n // n_splits)
    sizes[: n % n_splits] += 1
    folds, start = [], 0
    for size in sizes:
        test = np.zeros(n, bool)
        test[perm[start : start + size]] = True
        folds.append((np.flatnonzero(~test), np.flatnonzero(test)))
        start += size
    return folds


def loso_folds(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(train, test)] leaving out one group at a time, groups in sorted order."""
    return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in sorted(set(groups))]


def _standardize(X, tr, te, clip=None):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    if clip is not None:
        Xtr, Xte = Xtr.clamp(-clip, clip), Xte.clamp(-clip, clip)
    return Xtr, Xte


def _lifted_eigh(K, alphas):
    """(U, inv): eigenvectors of K with the constant direction lifted to the last column, and inv[a, j] =
    1 / (s_j + alphas[a]) with inv[:, -1] = 0, so the intercept is unpenalized. K must come from centred features."""
    n = K.shape[0]
    M = K + (10 * K.diagonal().sum() + 1.0) / n
    try:
        s, U = torch.linalg.eigh(M)
    except torch.linalg.LinAlgError:  # cuSOLVER occasionally fails to converge; LAPACK on CPU does not
        s, U = (torch.from_numpy(a).to(M.device) for a in np.linalg.eigh(M.cpu().numpy()))
    s = s.clamp_min(0)
    inv = 1.0 / (s[None, :] + alphas[:, None])
    inv[:, -1] = 0.0
    return U, inv


def _pearson(pred, Y) -> np.ndarray:
    pc, yc = pred - pred.mean(0), Y - Y.mean(0)
    return ((pc * yc).sum(0) / (pc.norm(dim=0) * yc.norm(dim=0))).cpu().numpy()


def _alphas(device):
    return torch.tensor(ALPHAS, dtype=torch.float64, device=device)


def cv_predict(X, Y, folds, device):
    """Out-of-fold predictions (n, t). X (n, p) and Y (n, t) float64 tensors on device; alpha per target by GCV."""
    al = _alphas(device)
    pred = torch.zeros_like(Y)
    for tr, te in folds:
        Xtr, Xte = _standardize(X, tr, te)
        ym = Y[tr].mean(0)
        U, inv = _lifted_eigh(Xtr @ Xtr.T, al)
        Uy = U.T @ (Y[tr] - ym)
        G = (U**2) @ inv.T  # (n, A) diagonal of the hat-residual operator per alpha
        c_all = torch.einsum("ij,aj,jt->ait", U, inv, Uy)  # (A, n, t) dual coefficients
        best = ((c_all / G.T[:, :, None]) ** 2).sum(1).argmin(0)  # LOO residual_i = c_i / G_ii
        c = c_all[best, :, torch.arange(Y.shape[1], device=device)].T
        pred[te] = (Xte @ Xtr.T) @ c + ym
    return pred


def cv_r(X, Y, folds, device) -> np.ndarray:
    """(t,) Pearson r of the GCV kernel ridge's out-of-fold predictions."""
    return _pearson(cv_predict(X, Y, folds, device), Y)


def _center(K, Kte, idx):
    """Kernels re-centred on the rows idx of K (= centring the features on those rows)."""
    Ksub = K[idx][:, idx]
    kbar_tr, kbar_all = Ksub.mean(1), Ksub.mean()
    Kc = Ksub - kbar_tr[:, None] - kbar_tr[None, :] + kbar_all
    Ktec = Kte[:, idx] - Kte[:, idx].mean(1)[:, None] - kbar_tr[None, :] + kbar_all
    return Kc, Ktec


def _predict_all_alphas(K, Kte, y, al):
    """(A, m, t) predictions for every alpha, in y's dtype. The eigendecomposition and U'y run in float64; the
    (m, n) x (n, t) products run in y's dtype (float32 for voxels, where they dominate the cost)."""
    U, inv = _lifted_eigh(K, al)
    yd = y.double()
    ym = yd.mean(0)
    Z = (U.T @ (yd - ym)).to(y.dtype)
    KU = (Kte @ U).to(y.dtype)
    return torch.einsum("mn,an,nt->amt", KU, inv.to(y.dtype), Z) + ym.to(y.dtype)


def loso_predict(X, Y, folds, groups, device):
    """Out-of-fold predictions (n, t) in Y's dtype. X (n, p) float64; alpha per target by inner leave-one-group-out
    squared error on each outer training fold."""
    al = _alphas(device)
    pred = torch.zeros_like(Y)
    for tr, te in folds:
        Xtr, Xte = _standardize(X, tr, te, CLIP)
        K, Kte = Xtr @ Xtr.T, Xte @ Xtr.T
        g, Ytr = groups[tr], Y[tr]
        sse = torch.zeros(len(al), Y.shape[1], dtype=Y.dtype, device=device)
        for s in np.unique(g):
            a = torch.as_tensor(np.flatnonzero(g != s), device=device)
            b = torch.as_tensor(np.flatnonzero(g == s), device=device)
            Kc, Kbc = _center(K, K[b], a)
            sse += ((_predict_all_alphas(Kc, Kbc, Ytr[a], al) - Ytr[b][None]) ** 2).sum(1)
        best = sse.argmin(0)
        p = _predict_all_alphas(K, Kte, Ytr, al)
        pred[te] = p[best, :, torch.arange(Y.shape[1], device=device)].T
    return pred


def loso_cv_r(X, Y, folds, groups, device) -> np.ndarray:
    """(t,) Pearson r of the leave-one-story-out kernel ridge's out-of-fold predictions."""
    return _pearson(loso_predict(X, Y, folds, groups, device), Y)
