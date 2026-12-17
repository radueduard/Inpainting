"""HaLRTC: high-accuracy low-rank tensor completion, on the derotated stack.

Reference: J. Liu, P. Musialski, P. Wonka, J. Ye, "Tensor completion for
estimating missing values in visual data", IEEE TPAMI 35(1), 2013.

Model-based temporal baseline: the space-time tensor around each damaged strip
is completed by minimising the sum of nuclear norms of its three unfoldings.
"""

from __future__ import annotations

import numpy as np

from .base import InfillInput
from .solver import boxes_around
from .temporal import aligned_references


def _svt(M, tau):
    """Singular value soft-thresholding of a wide matrix, through its Gram matrix."""
    if M.shape[0] > M.shape[1]:
        return _svt(M.T, tau).T
    w, V = np.linalg.eigh(M @ M.T)
    s = np.sqrt(np.maximum(w, 0))
    g = np.where(s > tau, 1 - tau / np.maximum(s, 1e-300), 0.0)
    return (V * g) @ (V.T @ M)


def halrtc(T, known, n_iter=100, rho=1e-2, rate=1.05, tol=1e-4):
    X = np.where(known, T, 0.0)
    X = np.where(known, X, X.sum() / max(known.sum(), 1))
    Y = [np.zeros(T.shape) for _ in range(T.ndim)]
    for _ in range(n_iter):
        M = []
        for i in range(T.ndim):
            A = np.moveaxis(X + Y[i] / rho, i, 0)
            M.append(np.moveaxis(_svt(A.reshape(A.shape[0], -1), 1 / (T.ndim * rho)).reshape(A.shape), 0, i))
        new = np.where(known, T, sum(m - y / rho for m, y in zip(M, Y)) / T.ndim)
        Y = [y - rho * (m - new) for m, y in zip(M, Y)]
        done = np.linalg.norm(new - X) <= tol * np.linalg.norm(X)
        X = new
        rho *= rate
        if done:
            break
    return X


class HaLRTC:
    name = "halrtc"

    def __init__(self, n_iter=100, margin=24):
        self.n_iter, self.margin = n_iter, margin

    def __call__(self, x: InfillInput) -> np.ndarray:
        img = x.damaged.astype(np.float64)
        valid = np.ones(img.shape, bool) if x.valid is None else x.valid
        al = aligned_references(x, detrend=True)
        out = img.copy()
        for y0, y1, x0, x1 in boxes_around(x.mask & valid, self.margin):
            sl = np.s_[y0:y1, x0:x1]
            T = np.stack([(img - al.background)[sl]] + [a.img[sl] for a in al.refs], axis=-1)
            known = np.stack([(valid & ~x.mask)[sl]] + [a.ok[sl] for a in al.refs], axis=-1)
            if not known.any():
                continue
            # Off the disk nothing is missing: keep those entries as zeros of the detrended data
            mu, sd = T[known].mean(), T[known].std() or 1.0
            off = ~valid[sl]
            T, known = np.where(off[..., None], mu, T), known | off[..., None]
            out[sl] = halrtc((T - mu) / sd, known, self.n_iter)[..., 0] * sd + mu + al.background[sl]
        return np.where(x.mask & valid, out, img)
