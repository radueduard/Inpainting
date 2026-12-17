"""Coupling between the PMI products of one time step.

Line-of-sight field and inversion are tied by  B_los = a B cos(gamma) + b  up to
a residual of scale s. The three parameters are fitted on the undamaged pixels
of the same frame. Filling one product with the others fixed turns the penalty
into one more quadratic term for CSTR, so the products are solved in
Gauss-Seidel sweeps.

The azimuth is filled as (B_t cos 2 psi, B_t sin 2 psi), where its 180 deg
ambiguity disappears and noisy weak-field pixels carry little weight.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..prep import PRODUCT_SCALE
from .base import InfillInput
from .cstr import CSTR, fit_to_target, local_mean
from .temporal import aligned_references

COUPLED = ("blos", "bmag", "binc")


@dataclass
class LosFit:
    a: float
    b: float
    s: float             # robust residual scale [G]
    n: int               # pixels used


def fit_los(blos, bmag, binc, ok, max_fit=200_000) -> LosFit:
    """Robust fit of B_los = a B cos(gamma) + b (physical units, degrees) on pixels `ok`.

    The slope comes from the strong fields, since noise in B cos(gamma) dilutes it
    elsewhere; without at least 10 such pixels it is 1, the value of the identity."""
    idx = np.flatnonzero(ok)
    if idx.size < 100:
        raise ValueError("not enough undamaged pixels to fit the line-of-sight identity")
    idx = idx[:: max(idx.size // max_fit, 1)]
    X = bmag.flat[idx] * np.cos(np.deg2rad(binc.flat[idx]))
    Y = blos.flat[idx]

    def huber(sel):
        A = np.stack([X[sel], np.ones(int(sel.sum()))], axis=1)
        w = np.ones(len(A))
        for _ in range(15):
            sw = np.sqrt(w)
            a, b = np.linalg.lstsq(A * sw[:, None], Y[sel] * sw, rcond=None)[0]
            r = np.abs(Y[sel] - a * X[sel] - b)
            w = np.minimum(1.0, 1.345 * (1.4826 * np.median(r) + 1e-9) / np.maximum(r, 1e-12))
        return a, b

    def scale(a, b):
        return 1.4826 * np.median(np.abs(Y - a * X - b)) + 1e-9

    a, b = huber(np.ones(X.size, bool))
    # X is noisy too, which biases the slope low where the field is within the noise
    strong = np.abs(X) > 5 * scale(a, b)
    a = huber(strong)[0] if strong.sum() >= 10 else 1.0
    b = float(np.median(Y[~strong] - a * X[~strong])) if (~strong).any() else b
    s = scale(a, b)
    return LosFit(float(a), float(b), float(s), int(idx.size))


def _scale(x: InfillInput, product):
    prep = x.trial.meta.get("prep") if x.trial is not None else None
    return prep["scale"] if prep else PRODUCT_SCALE[product]


def coupling_term(product, est, fit: LosFit, s2):
    """(target, weight) in physical units for `product`, the other two held fixed."""
    blos, bmag, binc = est["blos"], est["bmag"], est["binc"]
    cos = np.cos(np.deg2rad(binc))
    if product == "blos":
        return fit.a * bmag * cos + fit.b, 1.0 / s2
    if product == "bmag":
        g = fit.a * cos
        safe = np.where(np.abs(g) > 0.05, g, 1.0)
        return np.maximum((blos - fit.b) / safe, 0.0), np.where(np.abs(g) > 0.05, g ** 2 / s2, 0.0)
    if product == "binc":
        # exact solution of the identity; weight from the slope half-way to it
        target = np.rad2deg(np.arccos(np.clip((blos - fit.b) / (fit.a * np.maximum(bmag, 1.0)), -1, 1)))
        slope = fit.a * bmag * np.sin(np.deg2rad(0.5 * (target + binc))) * np.pi / 180
        return target, slope ** 2 / s2
    raise ValueError(product)


class CoupledCSTR:
    """Joint fill of the products of one time step: dict of inputs -> dict of filled images.

    lam: weight of the coupling (1 = its measured precision). estimated_weight: factor on it
    where one of the other products is itself damaged. Products other than
    blos / bmag / binc / bazi are filled by `cstr` alone.
    """

    def __init__(self, cstr: CSTR | None = None, lam=1.0, sweeps=2, estimated_weight=0.1, azimuth=None,
                 name=None):
        self.cstr = cstr or CSTR()
        self.lam, self.sweeps, self.estimated_weight = lam, sweeps, estimated_weight
        self.azimuth = azimuth or CSTR(prior="tv", mu=self.cstr.mu, tv=self.cstr.tv, detrend=False,
                                       temporal=self.cstr.temporal)
        self.name = name or self.cstr.name + "+coupling"
        self.fit: LosFit | None = None

    def __call__(self, inputs: dict[str, InfillInput], start: dict[str, np.ndarray] | None = None):
        """start: results of `cstr` on each product alone, if already available."""
        start = start or {}
        inputs = {p: x.with_mask("mask_uncertain") for p, x in inputs.items()}
        out = {p: start[p] if p in start else self.cstr.solve(x) for p, x in inputs.items() if p != "bazi"}
        if all(p in inputs for p in COUPLED):
            self._magnetic(inputs, out)
        if "bazi" in inputs:
            bt = None
            if "bmag" in out and "binc" in out:
                bt = transverse(out["bmag"] * _scale(inputs["bmag"], "bmag"),
                                out["binc"] * _scale(inputs["binc"], "binc"))
            out["bazi"] = fill_azimuth(inputs["bazi"], self.azimuth, bt)
        return out

    @staticmethod
    def _fit(inputs, est, clean):
        """Fit on the undamaged pixels of this time step and of the references: the relation is a
        property of the instrument, and one frame may have few intact strong fields."""
        steps = [(est["blos"], est["bmag"], est["binc"], clean)]
        for side in ("past_trials", "future_trials"):
            for ts in zip(*(getattr(inputs[p], side) for p in COUPLED)):
                ok = np.logical_and.reduce([~t.mask_uncertain if t.valid is None else t.valid & ~t.mask_uncertain
                                            for t in ts])
                steps.append((*(t.damaged * _scale(inputs[p], p) for p, t in zip(COUPLED, ts)), ok))
        oks = [s[3] for s in steps]
        return fit_los(*(np.concatenate([s[k][ok] for s, ok in zip(steps, oks)]) for k in range(3)),
                       np.ones(sum(int(ok.sum()) for ok in oks), bool))

    def _magnetic(self, inputs, out):
        sc = {p: _scale(inputs[p], p) for p in COUPLED}
        est = {p: out[p] * sc[p] for p in COUPLED}
        valid = np.logical_and.reduce([np.ones(est[p].shape, bool) if inputs[p].valid is None
                                       else inputs[p].valid for p in COUPLED])
        known = {p: valid & ~inputs[p].mask for p in COUPLED}
        clean = known["blos"] & known["bmag"] & known["binc"]
        self.fit = f = self._fit(inputs, est, clean)
        for _ in range(self.sweeps):
            for p in COUPLED:
                x = inputs[p]
                if not x.mask.any():
                    continue
                r = est["blos"] - f.a * est["bmag"] * np.cos(np.deg2rad(est["binc"])) - f.b
                # the identity holds less well in active regions: local residual, never below s
                s2 = np.maximum(local_mean(r ** 2, clean, self.cstr.window), f.s ** 2)
                target, w = coupling_term(p, est, f, s2)
                others = np.logical_and.reduce([known[o] for o in COUPLED if o != p])
                w = self.lam * w * np.where(others, 1.0, self.estimated_weight) * valid
                out[p] = self.cstr.solve(x, init=out[p], extra=[(target / sc[p], w * sc[p] ** 2)])
                est[p] = out[p] * sc[p]


def transverse(bmag, binc):
    return np.abs(bmag * np.sin(np.deg2rad(binc)))


def fill_azimuth(x: InfillInput, method, bt: np.ndarray | None = None) -> np.ndarray:
    """Azimuth through the doubled-angle pair (B_t cos 2 psi, B_t sin 2 psi).

    method: any infill method, run on the two components as plain images.
    bt: transverse field of the current frame (filled); None gives unit weights.
    The derotated references are weighted with this same `bt`, not with their
    own: that would need field strength, inclination and azimuth all received in
    the reference, which leaves many pixels without any reference.

    The angle is then fitted to the received azimuth coefficients, each pixel
    weighted by its angular variance sigma_Q^2 / (2 B_t)^2.
    """
    x = x.with_mask("mask_uncertain")
    if not x.mask.any():
        return x.damaged.astype(np.float64)
    period = x.period or 180.0 / _scale(x, "bazi")
    x = replace(x, period=period)
    to2 = 2 * np.pi / period                                # image units -> doubled angle [rad]
    bt = np.ones(x.damaged.shape) if bt is None else np.maximum(bt, 1e-6)
    valid = np.ones(x.mask.shape, bool) if x.valid is None else x.valid
    known = valid & ~x.mask
    refs = aligned_references(x, detrend=False).refs
    past, future = [a for a in refs if a.offset < 0], [a for a in refs if a.offset > 0]

    def component(trig):
        y = replace(x, damaged=np.where(x.mask, 0.0, bt * trig(x.damaged * to2)), trial=None,
                    past=[bt * trig(a.img * to2) for a in past], past_masks=[~a.ok for a in past],
                    future=[bt * trig(a.img * to2) for a in future], future_masks=[~a.ok for a in future],
                    past_trials=[], future_trials=[], wcs=None, past_wcs=[], future_wcs=[],
                    product=None, period=None, cache={})
        return np.where(x.mask, method(y), y.damaged), y

    (Q, yq), (U, yu) = component(np.cos), component(np.sin)
    angle = np.where(x.mask, np.mod(np.arctan2(U, Q) / to2, period), x.damaged)
    if x.trial is None:
        return angle

    # scatter of one component around its reference (around its neighbours if there is none)
    s2, seen = np.zeros(x.mask.shape), np.zeros(x.mask.shape, bool)
    for qr, ur, a in zip(yq.past + yq.future, yu.past + yu.future, past + future):
        new = a.ok & known & ~seen
        s2[new] = (0.5 * ((Q - qr) ** 2 + (U - ur) ** 2))[new]
        seen |= new
    if not seen.any():
        s2 = 0.5 * ((Q - np.roll(Q, 1, 1)) ** 2 + (U - np.roll(U, 1, 1)) ** 2)
        seen = known & np.roll(known, 1, 1)
    s2 = local_mean(s2, seen, 12.0)
    var = s2 / np.maximum(np.hypot(Q, U), 1e-9) ** 2 / to2 ** 2
    var = np.clip(var, 1.0, period ** 2 / 12)               # at most that of a random angle
    return fit_to_target(x, angle, np.where(valid, 1.0 / var, 0.0))
