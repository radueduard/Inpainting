"""Rotation-compensated 3-D frequency selective extrapolation (MC-3D-FSE).

Reference: J. Seiler, A. Kaup, "Motion compensated three-dimensional frequency
selective extrapolation for improved error concealment in video
communication", J. Vis. Commun. Image R. 22(3), 2011.

The 2-D method of :mod:`hmi_infill.infill.fse` extended to a space-time area
over the damaged frame and its references. Solar differential rotation
(:mod:`hmi_infill.geometry`) replaces block motion search. The model is a
sparse sum of 3-D DFT functions, fitted with the weight

    w(m, n, k) = rho ** dist((m, n), block centre) * rho_t ** |k|

times 1 for received pixels, delta for already concealed ones, 0 for damaged
reference pixels and unknown ones.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy import ndimage

from .base import InfillInput
from .temporal import aligned_references


@njit(cache=True, fastmath=True)
def _fse3_iterate(Rr, Ri, Wr, Wi, n_iter, gamma):
    """`_fse_iterate` in 3-D, on the half spectrum (real signals).

    R: (T, M, N//2+1) DFT of the weighted residual, updated in place.
    W: (T, 2M, 2N) DFT of the weights, repeated periodically along the last
    two axes so that the inner loop needs no modulo.
    """
    T, M, K = Rr.shape
    N = Wr.shape[2] // 2
    Gr, Gi = np.zeros((T, M, K)), np.zeros((T, M, K))
    W0 = Wr[0, 0, 0]
    if W0 <= 0:
        return Gr, Gi
    for _ in range(n_iter):
        best, k0, k1, k2 = -1.0, 0, 0, 0
        for t in range(T):
            for a in range(M):
                for b in range(K):
                    v = Rr[t, a, b] ** 2 + Ri[t, a, b] ** 2
                    if v > best:
                        best, k0, k1, k2 = v, t, a, b
        p0, p1, p2 = (-k0) % T, (-k1) % M, (-k2) % N
        self_conj = p0 == k0 and p1 == k1 and p2 == k2
        cr = gamma * Rr[k0, k1, k2] / W0
        ci = 0.0 if self_conj else gamma * Ri[k0, k1, k2] / W0
        Gr[k0, k1, k2] += cr
        Gi[k0, k1, k2] += ci
        if not self_conj and p2 < K:
            Gr[p0, p1, p2] += cr
            Gi[p0, p1, p2] -= ci
        for t in range(T):
            tm, tp = (t - k0) % T, (t + k0) % T
            for a in range(M):
                am, ap = (a - k1) % M, (a + k1) % M
                for b in range(K):
                    wr, wi = Wr[tm, am, b - k2 + N], Wi[tm, am, b - k2 + N]
                    ur, ui = cr * wr - ci * wi, cr * wi + ci * wr
                    if not self_conj:
                        wr, wi = Wr[tp, ap, b + k2], Wi[tp, ap, b + k2]
                        ur += cr * wr + ci * wi
                        ui += cr * wi - ci * wr
                    Rr[t, a, b] -= ur
                    Ri[t, a, b] -= ui
    return Gr, Gi


def extrapolate_volume(f, w, n_iter=200, gamma=0.5):
    """3-D FSE on one area: f, w of shape (T, M, N), f ignored where w == 0. Returns the model."""
    R = np.fft.rfftn(np.where(w > 0, f, 0.0) * w)
    W = np.tile(np.fft.fftn(w), (1, 1, 2))
    Gr, Gi = _fse3_iterate(R.real.copy(), R.imag.copy(), W.real.copy(), W.imag.copy(), n_iter, gamma)
    return np.fft.irfftn(Gr + 1j * Gi, s=f.shape, axes=(0, 1, 2)) * f.size


class MC3DFSE:
    """Spatio-temporal infill by 3-D FSE on derotated references.

    block, border, rho, gamma, n_iter, delta: as in FSE. rho_t: weight per frame
    of time distance. detrend: remove limb darkening / rotation velocity first.
    """
    name = "mc3dfse"

    def __init__(self, block=8, border=12, rho=0.8, rho_t=0.8, gamma=0.5, n_iter=200, delta=0.2,
                 detrend=True, truncated_refs=True):
        self.block, self.border, self.rho, self.rho_t = block, border, rho, rho_t
        self.gamma, self.n_iter, self.delta, self.detrend = gamma, n_iter, delta, detrend
        self.truncated_refs = truncated_refs

    def __call__(self, x: InfillInput) -> np.ndarray:
        img = x.damaged.astype(np.float64)
        valid = np.ones(img.shape, bool) if x.valid is None else x.valid
        todo = x.mask & valid
        known = ~x.mask & valid
        if not todo.any():
            return img
        al = aligned_references(x, detrend=self.detrend, truncated_ok=self.truncated_refs)
        stack = sorted([(a.offset, a.img, a.ok) for a in al.refs] + [(0, img - al.background, known)],
                       key=lambda q: q[0])
        cur = [k for k, _, _ in stack].index(0)
        B, S = self.block, self.border
        A = B + 2 * S

        data = stack[cur][1][known]
        mu, sd = data.mean(), data.std() or 1.0
        f = np.stack([np.pad(np.where(ok, (im - mu) / sd, 0.0), S) for _, im, ok in stack])
        wmap = np.stack([np.pad(ok.astype(np.float64), S) * self.rho_t ** abs(k) for k, _, ok in stack])
        todo_p = np.pad(todo, S)
        yy, xx = np.mgrid[:A, :A]
        c = S + (B - 1) / 2
        decay = self.rho ** np.hypot(yy - c, xx - c)

        dist = ndimage.distance_transform_edt(todo)
        H, Wd = img.shape
        blocks = sorted((dist[by:by + B, bx:bx + B][todo[by:by + B, bx:bx + B]].min(), by, bx)
                        for by in range(0, H, B) for bx in range(0, Wd, B)
                        if todo[by:by + B, bx:bx + B].any())
        for _, by, bx in blocks:
            sl = np.s_[:, by:by + A, bx:bx + A]
            vol = f[sl]
            w = wmap[sl] * decay
            if vol.shape[1:] != (A, A) or not (w > 0).any():
                continue
            g = extrapolate_volume(vol, w, self.n_iter, self.gamma)[cur]
            inner = np.s_[by + S:by + S + B, bx + S:bx + S + B]
            t = todo_p[inner]
            f[cur][inner][t] = g[S:S + B, S:S + B][t]
            wmap[cur][inner][t] = self.delta
        out = f[cur][S:-S, S:-S] * sd + mu + al.background
        return np.where(todo, out, img)
