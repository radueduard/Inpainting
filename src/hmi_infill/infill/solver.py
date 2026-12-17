"""Box-constrained smooth solver used by CSTR.

    min_{lo <= d <= hi}  sum_p tv_p phi_eps(|grad x|_p) + 1/2 sum_p q_p (x_p - t_p)^2 + 1/2 sum_j r_j d_j^2,

    x = base + W^-1 d

W^-1 is the linear inverse DWT (or the identity for pixel-domain problems) and
d the change of the wavelet coefficients, so every coefficient with lo = hi = 0
is untouched. Only bounding boxes around the free coefficients are processed:
the synthesis filters are local, so this is exact.

The method is monotone FISTA (Beck & Teboulle 2009) with backtracking, in
coefficients scaled to a unit Hessian diagonal. That scaling is diagonal, so
the constraint stays a box and the projection stays a clip.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit
from scipy import ndimage

from ..ccsds122.dwt_linear import inverse_lin, inverse_lin_adjoint

LEV = 3


def band_slices(shape, box):
    """(global slice, local slice, level) of the 10 subbands for pixel box (y0, y1, x0, x1)."""
    H, W = shape
    y0, y1, x0, x1 = box
    h, w = y1 - y0, x1 - x0
    out = []
    for lev in range(1, LEV + 1):
        for oy, ox in ((0, 1), (1, 0), (1, 1)) + (((0, 0),) if lev == LEV else ()):
            gy, gx, ly, lx = oy * (H >> lev), ox * (W >> lev), oy * (h >> lev), ox * (w >> lev)
            out.append((np.s_[gy + (y0 >> lev): gy + (y1 >> lev), gx + (x0 >> lev): gx + (x1 >> lev)],
                        np.s_[ly: ly + (h >> lev), lx: lx + (w >> lev)], lev))
    return out


def crop_coeffs(c, box):
    out = np.empty((box[1] - box[0], box[3] - box[2]), c.dtype)
    for g, l, _ in band_slices(c.shape, box):
        out[l] = c[g]
    return out


def boxes_around(mask, margin=16, align=8):
    """Disjoint aligned boxes covering every True pixel of `mask` with a margin."""
    H, W = mask.shape
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    boxes = []
    for s in ndimage.find_objects(lab):
        y0, y1 = max(s[0].start - margin, 0) // align * align, min(s[0].stop + margin, H)
        x0, x1 = max(s[1].start - margin, 0) // align * align, min(s[1].stop + margin, W)
        new = (y0, min(-(-y1 // align) * align, H), x0, min(-(-x1 // align) * align, W))
        while True:                                         # merge with everything it overlaps
            hit = [b for b in boxes if b[0] < new[1] and new[0] < b[1] and b[2] < new[3] and new[2] < b[3]]
            if not hit:
                break
            boxes = [b for b in boxes if b not in hit]
            hit.append(new)
            new = (min(b[0] for b in hit), max(b[1] for b in hit), min(b[2] for b in hit), max(b[3] for b in hit))
        boxes.append(new)
    return sorted(boxes)


@lru_cache(maxsize=1)
def _band_norms():
    """Squared norm of the synthesis function of each subband, in `band_slices` order."""
    n, box = 128, (0, 128, 0, 128)
    out = []
    for _, l, lev in band_slices((n, n), box):
        c = np.zeros((n, n))
        half = (n >> lev) // 2
        c[l[0].start + half, l[1].start + half] = 1.0
        out.append(float(np.sum(inverse_lin(c) ** 2)))
    return out


def _hessian_diag(h, box_shape, wavelet):
    """Approximate diagonal of W^-T diag(h) W^-1 for a pixel weight map h."""
    if not wavelet:
        return h
    out = np.empty(box_shape)
    for (_, l, lev), n2 in zip(band_slices(box_shape, (0, box_shape[0], 0, box_shape[1])), _band_norms()):
        s = 1 << lev
        out[l] = n2 * h.reshape(h.shape[0] // s, s, h.shape[1] // s, s).mean(axis=(1, 3))
    return out


@njit(cache=True)
def _value_grad(x, t, q, tv, edge_y, edge_x, eps, g):
    """Objective at x; its pixel-domain gradient is written to g."""
    H, W = x.shape
    f = 0.0
    g[:] = 0.0
    for i in range(H):
        for j in range(W):
            if q[i, j] > 0:
                r = x[i, j] - t[i, j]
                f += 0.5 * q[i, j] * r * r
                g[i, j] += q[i, j] * r
            w = tv[i, j]
            if w <= 0:
                continue
            dy = x[i + 1, j] - x[i, j] if edge_y[i, j] else 0.0
            dx = x[i, j + 1] - x[i, j] if edge_x[i, j] else 0.0
            m = np.sqrt(dx * dx + dy * dy)
            e = eps[i, j]
            if m <= e:
                f += w * m * m / (2 * e)
                s = w / e
            else:
                f += w * (m - e / 2)
                s = w / m
            if edge_y[i, j]:
                g[i + 1, j] += s * dy
                g[i, j] -= s * dy
            if edge_x[i, j]:
                g[i, j + 1] += s * dx
                g[i, j] -= s * dx
    return f


def solve_box(base, lo, hi, d0, t, q, tv, eps, valid, ridge=None, n_iter=100, tol=1e-5, wavelet=True):
    """Minimise the objective on one box. Returns (d, objective per iteration).

    base: image at d = 0; lo, hi, d0: bounds and start in the coefficient layout;
    t, q: quadratic target and weight; tv, eps: TV weight and Huber width per
    pixel; ridge: weight r of d^2 per coefficient; valid: gradients are only
    taken between valid pixels.
    """
    fwd = inverse_lin if wavelet else (lambda a: a)
    adj = inverse_lin_adjoint if wavelet else (lambda a: a)
    edge_y, edge_x = np.zeros(base.shape, bool), np.zeros(base.shape, bool)
    edge_y[:-1], edge_x[:, :-1] = valid[:-1] & valid[1:], valid[:, :-1] & valid[:, 1:]
    h = q + 4.0 * np.where(valid, tv / eps, 0.0)
    h = np.maximum(h, 1e-3 * (h.mean() + 1e-300))
    ridge = np.zeros(base.shape) if ridge is None else ridge
    s = 1.0 / np.sqrt(_hessian_diag(h, base.shape, wavelet) + ridge)
    rs2 = ridge * s * s
    free = hi > lo
    lo_s, hi_s = lo / s, hi / s
    g = np.empty(base.shape)

    def image(y):
        return base + fwd(y * s)

    def fg(y, grad=True):
        f = _value_grad(image(y), t, q, tv, edge_y, edge_x, eps, g) + 0.5 * float(np.sum(rs2 * y * y))
        return (f, np.where(free, s * adj(g) + rs2 * y, 0.0)) if grad else f

    y = np.clip(np.where(free, d0 / s, 0.0), lo_s, hi_s)
    z, tk, L = y.copy(), 1.0, 1.0
    f_y = fg(y, grad=False)
    hist = [f_y]
    small = 0
    for _ in range(n_iter):
        f_z, gz = fg(z)
        while True:
            new = np.clip(z - gz / L, lo_s, hi_s)
            step = new - z
            f_new = fg(new, grad=False)
            if f_new <= f_z + np.vdot(gz, step) + 0.5 * L * np.vdot(step, step) + 1e-12 * abs(f_z):
                break
            L *= 1.5
        tk1 = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        prev = y
        if f_new <= f_y:
            y, f_y = new, f_new
        z = y + (tk / tk1) * (new - y) + ((tk - 1) / tk1) * (y - prev)
        # a step that went up means the momentum overshot: restart it
        if y is prev:
            z, tk1 = y.copy(), 1.0
        tk = tk1
        hist.append(f_y)
        small = small + 1 if hist[-2] - f_y <= tol * abs(f_y) else 0
        if small >= 5:
            break
    return np.where(free, y * s, 0.0), hist
