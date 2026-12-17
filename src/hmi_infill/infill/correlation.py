"""Temporal prediction from the statistics measured between time steps.

The fixed weights of CSTR treat the references as independent. Here the
half variance of the difference between two aligned frames (the variogram
gamma) is measured locally as a function of their time distance, on every pair
of received frames. The references are intact where the current frame is not,
so most of these statistics come from the place of the hole itself. Assuming
that they only depend on the time distance, ordinary kriging gives the weights
a_k >= 0, sum a_k = 1, of the best prediction t = sum a_k r_k and its variance.

Two references that share the same evolution are not counted twice, and where
the structure is renewed between frames the variance is large and the spatial
prior takes over. Differences are used rather than covariances because those
need a local mean: shrinking towards it erases active regions next to noisy
quiet Sun. Everything is estimated from the frames at hand; nothing is trained
beforehand.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import ndimage


def lag_variograms(frames, sigma, min_pixels=100):
    """{time distance: map of 1/2 <(f_t - f_s)^2>} over a Gaussian window of `sigma` pixels.

    frames: list of (offset, image, ok). Made non-decreasing in time distance.
    """
    terms = {}
    for (oa, a, ka), (ob, b, kb) in combinations(frames, 2):
        ok = ka & kb
        if ok.any():
            terms.setdefault(abs(oa - ob), []).append((np.where(ok, 0.5 * (a - b) ** 2, 0.0), ok))
    out, below = {}, 0.0
    for lag in sorted(terms):
        n = sum(int(ok.sum()) for _, ok in terms[lag])
        if n < min_pixels:
            continue
        v = sum(p for p, _ in terms[lag])
        c = sum(ok.astype(np.float64) for _, ok in terms[lag])
        num, den = (ndimage.gaussian_filter(q, sigma, mode="constant") for q in (v, c))
        k = 1e-3                                     # weight of the box-wide value
        below = out[lag] = np.maximum((num + k * v.sum() / n) / (den + k), below)
    return out


def predict(current, refs, where, sigma=12.0):
    """Ordinary kriging of the current frame from its references.

    current: (image, ok); refs: list of (offset, image, ok); where: pixels to
    predict. Returns (target, variance) maps; the variance is infinite outside
    `where` and where no reference is available.
    """
    target, var = np.zeros(where.shape), np.full(where.shape, np.inf)
    gam = lag_variograms([(0, *current)] + list(refs), sigma)
    some = np.logical_or.reduce([ok for _, _, ok in refs]) if refs else np.zeros(where.shape, bool)
    ys, xs = np.nonzero(where & some)
    if not gam or ys.size == 0:
        return target, var
    lags = sorted(gam)
    g = {lag: gam[lag][ys, xs] for lag in lags}

    def gamma(lag):                                  # unobserved time distance: the nearest one
        return g[min(lags, key=lambda q: abs(q - lag))]

    n = len(refs)
    offs = [o for o, _, _ in refs]
    ok = np.stack([k[ys, xs] for _, _, k in refs], axis=1)
    val = np.stack([r[ys, xs] for _, r, _ in refs], axis=1)
    unit = np.maximum(gamma(lags[0]), 1e-12)         # solve in units of the smallest variogram
    G = np.zeros((ys.size, n, n))
    for i in range(n):
        for j in range(i):
            G[:, i, j] = G[:, j, i] = gamma(abs(offs[i] - offs[j])) / unit
    g0 = np.stack([gamma(abs(o)) / unit for o in offs], axis=1)

    A, b = np.zeros((ys.size, n + 1, n + 1)), np.ones((ys.size, n + 1))
    i = np.arange(n)
    A[:, :n, :n] = np.where(ok[:, :, None] & ok[:, None, :], G, 0.0)
    A[:, i, i] = np.where(ok, -0.05, 1.0)            # small nugget; unavailable references decouple
    A[:, :n, n] = A[:, n, :n] = ok
    b[:, :n] = np.where(ok, g0, 0.0)
    a = np.linalg.solve(A, b[..., None])[:, :n, 0]
    a = np.where(ok, np.maximum(a, 0.0), 0.0)
    s = a.sum(axis=1, keepdims=True)
    a = np.where(s > 1e-6, a / np.where(s > 1e-6, s, 1.0), ok / ok.sum(axis=1, keepdims=True))
    target[ys, xs] = np.sum(a * np.where(ok, val, 0.0), axis=1)
    v = 2 * np.sum(a * g0, axis=1) - np.einsum("pi,pij,pj->p", a, G, a)
    var[ys, xs] = unit * np.maximum(v, 0.5)
    return target, var
