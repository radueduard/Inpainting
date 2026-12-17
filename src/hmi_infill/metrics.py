"""Evaluation metrics, computed inside the infilled region."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity


def _region(mask, valid):
    m = np.asarray(mask, bool)
    if valid is not None:
        m = m & valid
    return m


def evaluate(estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray,
             valid: np.ndarray | None = None, scale: float = 1.0,
             data_range: float | None = None, period: float | None = None) -> dict:
    """Error statistics of `estimate` against `truth` inside `mask` (and `valid`).

    `scale` converts integer units to physical units (PrepInfo.scale), so that
    flux and errors are reported in G, m/s or DN. `period` (physical units)
    wraps errors for angles, e.g. 180 for the ambiguous azimuth.
    """
    m = _region(mask, valid)
    n = int(m.sum())
    if n == 0:
        return {"n_pixels": 0}
    e = (estimate[m].astype(np.float64) - truth[m]) * scale
    if period:
        e = (e + period / 2) % period - period / 2
    t = truth[m].astype(np.float64) * scale
    if data_range is None:
        ref = truth[valid] if valid is not None else truth
        data_range = float(np.ptp(ref)) * scale
    mse = float(np.mean(e ** 2))
    out = {
        "n_pixels": n,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(e))),
        "max_abs": float(np.max(np.abs(e))),
        "bias": float(np.mean(e)),
        "psnr": float(10 * np.log10(data_range ** 2 / mse)) if mse > 0 else float("inf"),
        # Signed and unsigned "flux" (sum over region; for magnetograms in G*px)
        "flux_rel_err": float(np.sum(e) / max(np.abs(np.sum(t)), 1e-12)),
        "unsigned_flux_rel_err": float((np.sum(np.abs(t + e)) - np.sum(np.abs(t))) / max(np.sum(np.abs(t)), 1e-12)),
        # Ratio of local variance: < 1 means the fill is too smooth
        "std_ratio": float(np.std(t + e) / np.std(t)) if np.std(t) > 0 else float("nan"),
    }
    out["ssim_bbox"] = ssim_bbox(estimate, truth, m, data_range / scale)
    return out


def ssim_bbox(estimate, truth, mask, data_range) -> float:
    """SSIM over the bounding box of the mask (SSIM needs a 2-D window)."""
    ys, xs = np.nonzero(mask)
    y0, y1 = max(ys.min() - 4, 0), min(ys.max() + 5, mask.shape[0])
    x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, mask.shape[1])
    a = estimate[y0:y1, x0:x1].astype(np.float64)
    b = truth[y0:y1, x0:x1].astype(np.float64)
    if min(a.shape) < 7:
        return float("nan")
    _, smap = structural_similarity(a, b, data_range=data_range, full=True)
    return float(smap[mask[y0:y1, x0:x1]].mean())


# --------------------------------------------------------------------------
# Physical quantities
# --------------------------------------------------------------------------

def pil_map(blos: np.ndarray, threshold: float = 100.0, radius: int = 2) -> np.ndarray:
    """Polarity inversion lines: pixels next to both polarities stronger than `threshold` [G].

    Both strong polarities must lie within `radius` pixels (Schrijver 2007 style),
    and the sign of B_los must change between the pixel and its right or lower neighbour.
    """
    k = np.ones((2 * radius + 1,) * 2, bool)
    near = ndimage.binary_dilation(blos > threshold, k) & ndimage.binary_dilation(blos < -threshold, k)
    pos = blos > 0
    change = np.zeros(blos.shape, bool)
    change[:-1] |= pos[:-1] != pos[1:]
    change[:, :-1] |= pos[:, :-1] != pos[:, 1:]
    return near & change


def pil_metrics(estimate, truth, mask, valid=None, scale=1.0, threshold=100.0, tol=2) -> dict:
    """Length (pixels) of the inversion lines in the region, and F1 score of their position (+-tol px)."""
    m = _region(mask, valid)
    v = np.ones(m.shape, bool) if valid is None else valid
    e, t = (pil_map(np.where(v, a, 0) * scale, threshold) for a in (estimate, truth))
    k = np.ones((2 * tol + 1,) * 2, bool)
    ne, nt = int((e & m).sum()), int((t & m).sum())
    prec = (e & m & ndimage.binary_dilation(t, k)).sum() / ne if ne else float("nan")
    rec = (t & m & ndimage.binary_dilation(e, k)).sum() / nt if nt else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if ne and nt and prec + rec > 0 else (0.0 if ne or nt else float("nan"))
    return {"pil_length": ne, "pil_length_true": nt, "pil_f1": float(f1)}


def power_spectrum(image, mask, valid=None, size=64, max_patches=64):
    """Azimuthally averaged power spectrum of Hann-windowed patches centred on the region.

    Returns (wavenumber in cycles/pixel, power), or None if no patch fits on the disk.
    """
    m = _region(mask, valid)
    v = np.ones(m.shape, bool) if valid is None else valid
    h = size // 2
    centres = [(y, x) for y in range(h, m.shape[0] - h + 1, h // 2) for x in range(h, m.shape[1] - h + 1, h)
               if v[y - h:y + h, x - h:x + h].all() and m[y - h // 2:y + h // 2, x - h // 2:x + h // 2].mean() > 0.4]
    if not centres:
        return None
    win = np.outer(np.hanning(size), np.hanning(size))
    P = 0.0
    centres = centres[:: -(-len(centres) // max_patches)]
    for y, x in centres:
        a = image[y - h:y + h, x - h:x + h].astype(np.float64)
        P = P + np.abs(np.fft.fft2((a - a.mean()) * win)) ** 2
    k = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None, :])
    bins = np.rint(k * size).astype(int)
    n = np.arange(1, h + 1)
    return n / size, np.array([P[bins == j].mean() for j in n]) / len(centres)


def spectrum_metrics(estimate, truth, mask, valid=None) -> dict:
    """RMS log10 ratio of the spectra, and power ratio in the upper half of the wavenumbers."""
    e, t = power_spectrum(estimate, mask, valid), power_spectrum(truth, mask, valid)
    if e is None or t is None:
        return {"ps_log_rms": float("nan"), "ps_high_ratio": float("nan")}
    r = np.log10((e[1] + 1e-12) / (t[1] + 1e-12))
    hi = e[0] > 0.25
    return {"ps_log_rms": float(np.sqrt(np.mean(r ** 2))),
            "ps_high_ratio": float(e[1][hi].sum() / max(t[1][hi].sum(), 1e-12))}
