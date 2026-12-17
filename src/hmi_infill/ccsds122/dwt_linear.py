"""Float, linear version of the CCSDS 122 9/7-M inverse DWT, and its adjoint.

Same lifting coefficients, boundary extensions and Mallat layout as
:mod:`hmi_infill.ccsds122.dwt`, without the floor rounding:

    C_j = x_{2j+1} - [ 9/16 (e_j + e_{j+1}) - 1/16 (e_{j-1} + e_{j+2}) ]     e_j = x_{2j}
    D_j = e_j + 1/4 (C_{j-1} + C_j)

so that `inverse_lin` is a matrix W^-1 and `inverse_lin_adjoint` is its exact
transpose W^-T, as needed for the gradient of a pixel-domain objective with
respect to the wavelet coefficients.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .dwt import LEVELS


# 1-D transforms of every row. Extensions: e_{-1} = e_1, e_M = e_{M-1},
# e_{M+1} = e_{M-2}, C_{-1} = C_0 (see dwt.py).

@njit(cache=True)
def _fwd_rows(x, out):
    H, N = x.shape
    M = N // 2
    for i in range(H):
        for j in range(M):
            em = x[i, 2 * (j - 1)] if j > 0 else x[i, 2]
            e0 = x[i, 2 * j]
            e1 = x[i, 2 * min(j + 1, M - 1)]
            e2 = x[i, 2 * (j + 2)] if j + 2 < M else x[i, 2 * (2 * M - 1 - (j + 2))]
            out[i, M + j] = x[i, 2 * j + 1] - (9.0 * (e0 + e1) - (em + e2)) / 16.0
        for j in range(M):
            out[i, j] = x[i, 2 * j] + 0.25 * (out[i, M + max(j - 1, 0)] + out[i, M + j])


@njit(cache=True)
def _inv_rows(a, out):
    H, N = a.shape
    M = N // 2
    for i in range(H):
        for j in range(M):
            out[i, 2 * j] = a[i, j] - 0.25 * (a[i, M + max(j - 1, 0)] + a[i, M + j])
        for j in range(M):
            em = out[i, 2 * (j - 1)] if j > 0 else out[i, 2]
            e0 = out[i, 2 * j]
            e1 = out[i, 2 * min(j + 1, M - 1)]
            e2 = out[i, 2 * (j + 2)] if j + 2 < M else out[i, 2 * (2 * M - 1 - (j + 2))]
            out[i, 2 * j + 1] = a[i, M + j] + (9.0 * (e0 + e1) - (em + e2)) / 16.0


@njit(cache=True)
def _inv_rows_adjoint(y, out):
    """Transpose of `_inv_rows`: the two lifting steps transposed, in reverse order."""
    H, N = y.shape
    M = N // 2
    e = np.empty(M)
    for i in range(H):
        for j in range(M):
            e[j] = y[i, 2 * j]
        for j in range(M):                      # transpose of the predict step
            o = y[i, 2 * j + 1]
            out[i, M + j] = o
            e[j - 1 if j > 0 else 1] -= o / 16.0
            e[j] += 9.0 * o / 16.0
            e[min(j + 1, M - 1)] += 9.0 * o / 16.0
            e[j + 2 if j + 2 < M else 2 * M - 1 - (j + 2)] -= o / 16.0
        for j in range(M):                      # transpose of the update step
            out[i, j] = e[j]
            out[i, M + max(j - 1, 0)] -= 0.25 * e[j]
            out[i, M + j] -= 0.25 * e[j]


def _apply_rows(kernel, a):
    out = np.empty_like(a)
    kernel(a, out)
    return out


def _apply_cols(kernel, a):
    return _apply_rows(kernel, np.ascontiguousarray(a.T)).T


def _check(a, levels):
    out = np.array(a, dtype=np.float64, order="C")
    h, w = out.shape
    if h % (1 << levels) or w % (1 << levels) or min(h, w) >> levels < 2:
        raise ValueError(f"shape {out.shape}: sides must be multiples of {1 << levels} and "
                         f"at least {2 << levels}")
    return out


def forward_lin(image: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    """Linear 3-level forward DWT (W)."""
    out = _check(image, levels)
    h, w = out.shape
    for lev in range(levels):
        s = np.s_[: h >> lev, : w >> lev]
        a = _apply_rows(_fwd_rows, np.ascontiguousarray(out[s]))
        out[s] = _apply_cols(_fwd_rows, a)
    return out


def inverse_lin(coeffs: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    """Linear inverse DWT (W^-1)."""
    out = _check(coeffs, levels)
    h, w = out.shape
    for lev in reversed(range(levels)):
        s = np.s_[: h >> lev, : w >> lev]
        a = _apply_cols(_inv_rows, out[s])
        out[s] = _apply_rows(_inv_rows, np.ascontiguousarray(a))
    return out


def inverse_lin_adjoint(image: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    """Adjoint of the linear inverse DWT (W^-T): <W^-1 c, y> = <c, W^-T y>."""
    out = _check(image, levels)
    h, w = out.shape
    for lev in range(levels):
        s = np.s_[: h >> lev, : w >> lev]
        a = _apply_rows(_inv_rows_adjoint, np.ascontiguousarray(out[s]))
        out[s] = _apply_cols(_inv_rows_adjoint, a)
    return out
