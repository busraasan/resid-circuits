"""The kernel ridges predict what sklearn's ridge predicts, on seeded synthetic problems (CPU, float64).

GCV ridge (Tuckute) vs RidgeCV(alpha_per_target=True); leave-one-group-out ridge (Moth) vs Ridge with the alpha of
each target chosen by the same inner leave-one-group-out squared error. Tolerance: absolute 1e-8 on predictions of
unit-variance targets.
"""

import unittest

import numpy as np
import torch

from residcircuits.ridge import ALPHAS, CLIP, cv_predict, kfold, loso_folds, loso_predict

try:
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.model_selection import KFold
except ImportError:  # sklearn is a test-only reference
    KFold = None

ATOL = 1e-8


def problem(n, p, t, seed):
    """X with a few informative directions, Y = X B + noise at a different level per target."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)) * rng.uniform(0.5, 3, p) + rng.standard_normal(p)
    B = np.zeros((p, t))
    B[: min(p, 8)] = rng.standard_normal((min(p, 8), t))
    Y = X @ B + rng.standard_normal((n, t)) * np.geomspace(0.3, 30, t)
    return X, (Y - Y.mean(0)) / Y.std(0)


def standardized(X, tr, te, clip=None):
    mu, sd = X[tr].mean(0), X[tr].std(0, ddof=1) + 1e-8
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    if clip is not None:
        Xtr, Xte = np.clip(Xtr, -clip, clip), np.clip(Xte, -clip, clip)
    return Xtr, Xte


@unittest.skipIf(KFold is None, "needs scikit-learn as the reference")
class GCVRidge(unittest.TestCase):
    def test_kfold_equals_sklearn(self):
        for n in (1000, 988, 37):
            ours = kfold(n)
            ref = list(KFold(10, shuffle=True, random_state=42).split(np.arange(n)))
            self.assertEqual(len(ours), len(ref))
            for (a, b), (c, d) in zip(ours, ref):
                self.assertTrue(np.array_equal(a, c) and np.array_equal(b, d))

    def test_predictions_equal_ridgecv_per_target(self):
        for p in (300, 40):  # more features than training rows (kernel regime), and fewer
            with self.subTest(p=p):
                X, Y = problem(100, p, 6, seed=p)
                folds = kfold(100)
                got = cv_predict(torch.from_numpy(X), torch.from_numpy(Y), folds, "cpu").numpy()
                want = np.zeros_like(Y)
                chosen = set()
                for tr, te in folds:
                    Xtr, Xte = standardized(X, tr, te)
                    m = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(Xtr, Y[tr])
                    want[te] = m.predict(Xte)
                    chosen |= set(np.atleast_1d(m.alpha_).tolist())
                self.assertGreater(len(chosen), 1, "the problem must make targets pick different alphas")
                np.testing.assert_allclose(got, want, rtol=0, atol=ATOL)


@unittest.skipIf(KFold is None, "needs scikit-learn as the reference")
class LOSORidge(unittest.TestCase):
    def setUp(self):
        # No feature passes CLIP here: a clipped outer kernel is no longer centred, and the lift then is not exactly
        # sklearn's intercept (the reference behaviour, kept on purpose).
        self.X, self.Y = problem(120, 200, 5, seed=7)
        self.groups = np.repeat(np.array(["01", "02", "03", "04", "05", "06"]), 20)
        self.folds = loso_folds(self.groups)

    def reference(self):
        want = np.zeros_like(self.Y)
        for tr, te in self.folds:
            Xtr, Xte = standardized(self.X, tr, te, CLIP)
            g, Ytr = self.groups[tr], self.Y[tr]
            sse = np.zeros((len(ALPHAS), Ytr.shape[1]))
            for s in np.unique(g):
                a, b = g != s, g == s
                for i, alpha in enumerate(ALPHAS):
                    sse[i] += ((Ridge(alpha=alpha).fit(Xtr[a], Ytr[a]).predict(Xtr[b]) - Ytr[b]) ** 2).sum(0)
            for j, i in enumerate(sse.argmin(0)):
                want[te, j] = Ridge(alpha=ALPHAS[i]).fit(Xtr, Ytr[:, j]).predict(Xte)
        return want

    def test_folds_leave_out_each_group_once(self):
        tests = np.concatenate([te for _, te in self.folds])
        self.assertTrue(np.array_equal(np.sort(tests), np.arange(len(self.groups))))
        self.assertEqual([self.groups[te[0]] for _, te in self.folds], sorted(set(self.groups)))

    def test_predictions_equal_ridge_with_inner_loso_alpha(self):
        got = loso_predict(torch.from_numpy(self.X), torch.from_numpy(self.Y), self.folds, self.groups, "cpu")
        np.testing.assert_allclose(got.numpy(), self.reference(), rtol=0, atol=ATOL)

    def test_float32_targets_give_float32_predictions_close_to_float64(self):
        X = torch.from_numpy(self.X)
        p64 = loso_predict(X, torch.from_numpy(self.Y), self.folds, self.groups, "cpu")
        p32 = loso_predict(X, torch.from_numpy(self.Y).float(), self.folds, self.groups, "cpu")
        self.assertEqual(p32.dtype, torch.float32)
        np.testing.assert_allclose(p32.numpy(), p64.numpy(), rtol=0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
