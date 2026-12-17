"""References aligned with the frame being repaired: derotation and disk-fixed background.

Limb darkening (continuum) and the line-of-sight projection of rotation and of
the spacecraft velocity (Dopplergram) stay fixed to the disk while the solar
features rotate through them. They are therefore fitted on the undamaged pixels
of each frame, removed before warping, and added back for the target frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import derotate
from ..geometry.derotate import as_wcs
from .base import InfillInput


@dataclass
class AlignedRef:
    offset: int          # time offset in frames (< 0: past)
    img: np.ndarray      # warped onto the current frame, background removed if asked for
    ok: np.ndarray       # on the disk and received


@dataclass
class Alignment:
    background: np.ndarray         # disk-fixed background of the current frame (0 if none)
    refs: list[AlignedRef]


def _basis(product, u, v):
    """Background model on the disk; u, v in units of the disk radius."""
    q = 1 - np.sqrt(np.clip(1 - u * u - v * v, 0, 1))           # 1 - mu
    if product == "icnt":
        return [q ** k for k in range(6)]
    if product == "vlos":
        return [u ** i * v ** j for i in range(4) for j in range(4 - i)] + [q, q * q]
    return None


def disk_background(img, ok, wcs, product, max_fit=60_000) -> np.ndarray:
    """Robust least-squares fit of the disk-fixed background on the pixels `ok`.

    Zero off the disk, and everywhere for products without such a background.
    """
    out = np.zeros(img.shape)
    if wcs is None or product not in ("icnt", "vlos"):
        return out
    w = as_wcs(wcs)
    ys, xs = np.nonzero(ok)
    if ys.size < 500:
        return out
    step = max(ys.size // max_fit, 1)
    ys, xs = ys[::step], xs[::step]
    A = np.stack(_basis(product, (xs - w.x0) / w.r, (ys - w.y0) / w.r), axis=1)
    b = img[ys, xs].astype(np.float64)
    wt = np.ones(b.size)
    for _ in range(8):                                          # Tukey biweight
        sw = np.sqrt(wt)
        coef = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
        res = b - A @ coef
        s = 1.4826 * np.median(np.abs(res)) + 1e-9
        wt = np.clip(1 - (res / (4.685 * s)) ** 2, 0, None) ** 2
    yy, xx = np.indices(img.shape)
    u, v = (xx - w.x0) / w.r, (yy - w.y0) / w.r
    disk = u * u + v * v <= 1.0
    for c, f in zip(coef, _basis(product, u[disk], v[disk])):
        out[disk] += c * f
    return out


def aligned_references(x: InfillInput, detrend: bool = True, law: str = "snodgrass_magnetic",
                       truncated_ok: bool = True) -> Alignment:
    """Derotate every reference onto the current frame (cached in `x.cache`).

    Without pointing information the references are used as they are. Angles
    (`x.period`) are interpolated through their doubled-angle (cos, sin) pair.
    truncated_ok: use reference pixels that were only truncated (decoder midpoint);
    rejecting them can leave large areas without any reference.
    """
    key = ("aligned", detrend, law, truncated_ok)
    if key in x.cache:
        return x.cache[key]
    valid = np.ones(x.damaged.shape, bool) if x.valid is None else x.valid
    hole = x.trial.mask_uncertain if x.trial is not None else x.mask
    product = x.product if detrend else None
    bg = disk_background(x.damaged, valid & ~hole, x.wcs, product)
    refs = []
    for (k, img, m, wcs), rvalid in zip(x.references(truncated_ok), _ref_valid(x, valid)):
        ok = np.ascontiguousarray(rvalid & ~m)
        img = np.ascontiguousarray(img, np.float64)
        if wcs is None or x.wcs is None:
            refs.append(AlignedRef(k, np.where(ok, img, 0.0), ok & valid))
            continue
        img = img - disk_background(img, ok, wcs, product)
        if x.period:
            ph = img * (2 * np.pi / x.period)
            c, good = derotate(np.cos(ph), wcs, x.wcs, ok=ok, law=law)
            s, _ = derotate(np.sin(ph), wcs, x.wcs, ok=ok, law=law)
            warped = np.mod(np.arctan2(s, c) * x.period / (2 * np.pi), x.period)
        else:
            warped, good = derotate(img, wcs, x.wcs, ok=ok, law=law)
        good &= valid
        refs.append(AlignedRef(k, np.where(good, warped, 0.0), good))
    x.cache[key] = Alignment(bg, refs)
    return x.cache[key]


def _ref_valid(x, valid):
    trials = list(x.past_trials) + list(x.future_trials)
    if trials:
        return [valid if t.valid is None else t.valid for t in trials]
    return [valid] * (len(x.past) + len(x.future))
