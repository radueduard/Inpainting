"""CSTR: consistent spatio-temporal recovery in the CCSDS 122 coefficient domain.

    min_{lo <= c <= hi}  sum tv phi(|grad x|) + 1/2 sum_k w_k M_k (x - S_k x_k)^2 + coupling(x),   x = W^-1 c

Received coefficients are fixed, truncated ones stay inside their bit-plane
interval and lost ones are free. The result is projected with the integer DWT,
so it is exactly consistent with everything that was received.

Units. Both priors are written as negative log-likelihoods whose scales are
measured on the undamaged pixels around the hole (Gaussian window of `window`
pixels), so the same dimensionless `tv` and `mu` apply to every product, and to
the quiet Sun and active regions of one image:

* tv weight  = tv * 2 / <|grad x|>       (Laplacian prior on the gradient)
* w_k        = mu * decay^(|k|-1) / <(x - S_k x_k)^2>

Truncated coefficients. A box constraint alone lets the priors push a truncated
coefficient to the edge of its interval, which is worse than the midpoint the
decoder picks. All values in the interval being equally likely, its variance is
(hi - lo)^2 / 12, and 1/2 (c - midpoint)^2 / variance is added to the objective
(`interval_prior` scales it; 0 gives the bare box).

With ``temporal="correlated"`` the sum over the references is replaced by one
term, mu / v (x - t)^2, whose target and variance are the best linear prediction
from the statistics measured between time steps (see correlation.py).

With ``prior="pnp"`` the TV term is replaced by a BM4D denoiser in an ADMM loop.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import ndimage

from ..ccsds122 import dwt
from ..ccsds122.dwt_linear import inverse_lin
from .base import InfillInput
from .correlation import predict
from .consistency import _pad_like, fill_off_disk, project_consistent
from .mc3dfse import MC3DFSE
from .solver import boxes_around, crop_coeffs, solve_box
from .temporal import aligned_references


TUNED_MU = {"fixed": 0.25, "correlated": 0.5}


def local_mean(v, ok, sigma):
    """Gaussian-window mean of v over the pixels `ok` (global mean where there are none nearby)."""
    ok = np.asarray(ok, np.float64)
    if not ok.any():
        return np.ones(v.shape)
    num = ndimage.gaussian_filter(np.where(ok > 0, v, 0.0), sigma, mode="constant")
    den = ndimage.gaussian_filter(ok, sigma, mode="constant")
    mean = float(np.sum(v * ok) / ok.sum()) if np.isfinite(v).all() else float(np.mean(v[ok > 0]))
    k = 1e-3                                             # prior weight of the global mean
    return (num + k * mean) / (den + k)


class CSTR:
    """prior: "tv", "pnp" (BM4D) or "none". mu, tv: dimensionless weights (see module
    docstring), frozen on four frames of the development sequence with scripts/tune_cstr.py;
    mu=None takes the value found for the chosen `temporal`. decay: weight per extra frame of time distance. eps: Huber width in units of
    the local mean gradient. init: method for the initial fill of the lost pixels
    (default MC3DFSE). n_admm, sigma: PnP iterations and (first, last) denoiser strength in
    units of the local temporal residual.
    """

    def __init__(self, prior="tv", mu=None, tv=0.1, decay=0.8, eps=0.2, window=12.0, n_iter=120,
                 tol=1e-5, init=None, detrend=True, n_admm=4, sigma=(1.0, 0.4), law="snodgrass_magnetic",
                 interval_prior=1.0, truncated_refs=True, temporal="fixed",
                 name=None):
        if prior not in ("tv", "pnp", "none"):
            raise ValueError(prior)
        if temporal not in ("fixed", "correlated"):
            raise ValueError(temporal)
        self.temporal = temporal
        self.prior, self.mu, self.tv, self.decay = prior, TUNED_MU[temporal] if mu is None else mu, tv, decay
        self.eps, self.window, self.n_iter, self.tol = eps, window, n_iter, tol
        self.init = init or MC3DFSE()
        self.detrend, self.n_admm, self.sigma, self.law = detrend, n_admm, sigma, law
        self.interval_prior, self.truncated_refs = interval_prior, truncated_refs
        self.name = name or f"cstr_{prior}" + ("_corr" if temporal == "correlated" else "")
        self.history: list[list[float]] = []             # objective per box of the last run

    def __call__(self, x: InfillInput) -> np.ndarray:
        return self.solve(x)

    def initial(self, x: InfillInput) -> np.ndarray:
        lost = x.with_mask("mask_lost")
        est = np.where(lost.mask, self.init(lost), x.damaged) if lost.mask.any() else x.damaged
        return est.astype(np.float64)

    def solve(self, x: InfillInput, init: np.ndarray | None = None, extra=()) -> np.ndarray:
        """Fill `x`. init: starting image. extra: further quadratic terms, as (target, weight)
        image pairs adding 1/2 sum weight (x - target)^2 (used by the product coupling)."""
        wavelet = x.trial is not None
        x = x.with_mask("mask_uncertain")
        self.history = []
        base = x.damaged.astype(np.float64)
        if not x.mask.any():
            return base
        if init is None:
            init = self.initial(x)
        init = fill_off_disk(init, x)
        valid = np.ones(base.shape, bool) if x.valid is None else x.valid
        known = valid & ~x.mask
        al = aligned_references(x, detrend=self.detrend, law=self.law, truncated_ok=self.truncated_refs)
        bg = al.background
        pad = (lambda a: _pad_like(a, x.trial)) if wavelet else (lambda a: a)

        if wavelet:
            t = x.trial
            c0 = t.coeff_est.astype(np.int64)
            lo = np.where(t.coeff_lo == np.iinfo(np.int32).min, -np.inf, t.coeff_lo - c0.astype(np.float64))
            hi = np.where(t.coeff_hi == np.iinfo(np.int32).max, np.inf, t.coeff_hi - c0.astype(np.float64))
            d0 = (dwt.forward(pad(np.rint(init).astype(np.int64))) - c0).astype(np.float64)
        else:
            lo, hi = np.where(x.mask, -np.inf, 0.0), np.where(x.mask, np.inf, 0.0)
            d0 = init - base

        out = pad(base).copy()
        for box in boxes_around(pad(x.mask), margin=24):
            sl = np.s_[box[0]:box[1], box[2]:box[3]]
            p = {k: pad(v)[sl].astype(v.dtype) for k, v in
                 dict(base=base - bg, known=known, valid=valid, mask=x.mask, init=init - bg, bg=bg).items()}
            refs = [(a.offset, pad(a.img)[sl], pad(a.ok)[sl]) for a in al.refs]
            terms = [(pad(tg)[sl] - p["bg"], pad(w)[sl]) for tg, w in extra]
            b_lo, b_hi, b_d0 = ((crop_coeffs(a, box) if wavelet else a[sl]) for a in (lo, hi, d0))
            d = self._solve_box(p, refs, terms, b_lo, b_hi, np.clip(b_d0, b_lo, b_hi), wavelet)
            out[sl] += inverse_lin(d) if wavelet else d
        out = out[:base.shape[0], :base.shape[1]]
        out = np.where(x.mask, out, base)
        return project_consistent(out, x.trial).astype(np.float64) if wavelet else out

    # ------------------------------------------------------------------

    def _solve_box(self, p, refs, terms, lo, hi, d0, wavelet):
        base, known, valid = p["base"], p["known"], p["valid"]
        # local scale of the gradient, between known pixels only
        gy, gx = np.zeros(base.shape), np.zeros(base.shape)
        gy[:-1], gx[:, :-1] = np.diff(base, axis=0), np.diff(base, axis=1)
        inner = known.copy()
        inner[:-1] &= known[1:]
        inner[:, :-1] &= known[:, 1:]
        inner[-1], inner[:, -1] = False, False
        b = np.maximum(local_mean(np.hypot(gy, gx), inner, self.window), 1e-3)

        q, qt, resid = np.zeros(base.shape), np.zeros(base.shape), []
        for k, r, ok in refs:
            both = known & ok
            if not both.any():
                continue
            s2 = np.maximum(local_mean((base - r) ** 2, both, self.window), 1e-6 * b ** 2)
            w = np.where(ok & valid, self.mu * self.decay ** (abs(k) - 1) / s2, 0.0)
            if self.temporal == "fixed":
                q += w
                qt += w * r
            resid.append(np.sqrt(s2))
        if self.temporal == "correlated" and refs and self.mu > 0:
            tg, var = predict((base, known), refs, p["mask"] & valid, self.window)
            q = np.where(valid, self.mu / np.maximum(var, 1e-6 * b ** 2), 0.0)
            qt = q * tg
        for tg, w in terms:
            w = np.where(valid, w, 0.0)
            q += w
            qt += w * tg
        # off the disk the image is a known constant (already in `init`)
        q = np.where(valid, q, 25.0 / b ** 2)
        t = np.where(valid, qt / np.where(q > 0, q, 1.0), p["init"])
        tv = np.where(valid, self.tv * 2.0 / b, 0.0) if self.prior == "tv" else np.zeros(base.shape)
        eps = self.eps * b
        if self.prior == "none":                          # keep the start where nothing else is known
            q = np.where(q > 0, q, 1e-6 / b ** 2)
            t = np.where(qt == 0, p["init"], t) if not (refs or terms) else t
        width = np.where(hi > lo, hi - lo, np.inf)        # infinite for lost coefficients
        ridge = self.interval_prior * 12.0 / width ** 2 if wavelet else None
        kw = dict(tv=tv, eps=eps, valid=valid, ridge=ridge, n_iter=self.n_iter, tol=self.tol, wavelet=wavelet)
        if self.prior != "pnp":
            d, hist = solve_box(base, lo, hi, d0, t, q, **kw)
            self.history.append(hist)
            return d
        return self._admm(base, refs, lo, hi, d0, t, q, valid, resid, b, kw, wavelet)

    def _admm(self, base, refs, lo, hi, d, t, q, valid, resid, b, kw, wavelet):
        try:
            from bm4d import BM4DStages, bm4d
        except ImportError as e:
            raise ImportError("prior='pnp' needs the bm4d package: pip install 'hmi-infill[pnp]'") from e
        synth = inverse_lin if wavelet else (lambda a: a)
        # BM4D assumes one noise level: work in units of the local temporal residual
        unit = np.mean(resid, axis=0) if resid else b
        stack = sorted([(k, r, ok) for k, r, ok in refs] + [(0, None, None)], key=lambda a: a[0])
        cur = [k for k, _, _ in stack].index(0)
        u = np.zeros(base.shape)
        for sigma in np.geomspace(self.sigma[0], self.sigma[1], self.n_admm):
            v = base + synth(d) + u
            vol = np.stack([v if r is None else np.where(ok, r, v) for _, r, ok in stack], axis=-1)
            z = bm4d(np.ascontiguousarray(vol / unit[..., None]), float(sigma),
                     stage_arg=BM4DStages.HARD_THRESHOLDING)[..., cur] * unit
            rho = np.where(valid, 1.0 / (sigma * unit) ** 2, 0.0)
            tot = q + rho
            tgt = np.where(valid, (q * t + rho * (z - u)) / np.where(tot > 0, tot, 1.0), t)
            d, hist = solve_box(base, lo, hi, d, tgt, tot, **kw)
            self.history.append(hist)
            u = np.where(valid, u + base + synth(d) - z, 0.0)
        return d


def fit_to_target(x: InfillInput, target: np.ndarray, weight: np.ndarray, n_iter=100) -> np.ndarray:
    """Weighted least-squares fit to `target` among the images consistent with the received data.

    Unlike :func:`project_consistent`, which overwrites the wrong coefficients
    and keeps the others, this finds the closest consistent image."""
    solver = CSTR(prior="none", n_iter=n_iter, detrend=False)
    alone = replace(x, past=[], future=[], past_masks=[], future_masks=[], past_trials=[], future_trials=[],
                    past_wcs=[], future_wcs=[], cache={})
    return solver.solve(alone, init=target, extra=[(target, weight)])
