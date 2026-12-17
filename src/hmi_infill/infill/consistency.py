"""Consistency of a fill with the received CCSDS 122 data.

The decoder knows, for every wavelet coefficient, an interval containing its
true value: a single number (received in full), a finite interval (truncated
bit-planes) or everything (lost).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..ccsds122 import dwt
from ..pipeline import Trial
from .base import InfillInput


def _pad_like(image, trial):
    H, W = trial.coeff_lo.shape
    h, w = image.shape
    return np.pad(image, ((0, H - h), (0, W - w)), mode="edge")


def project_consistent(image: np.ndarray, trial: Trial) -> np.ndarray:
    """Integer image whose CCSDS 122 coefficients lie inside the received bounds.

    Round, integer DWT, clip to [coeff_lo, coeff_hi], inverse. The integer
    lifting transform is a bijection, so (for sides that are multiples of 8)
    re-encoding the result reproduces every received bit exactly.
    """
    c = dwt.forward(_pad_like(np.rint(image).astype(np.int64), trial))
    c = np.clip(c, trial.coeff_lo.astype(np.int64), trial.coeff_hi.astype(np.int64))
    h, w = image.shape
    return dwt.inverse(c)[:h, :w]


def is_consistent(image: np.ndarray, trial: Trial) -> bool:
    c = dwt.forward(_pad_like(np.rint(image).astype(np.int64), trial))
    return bool(np.all((c >= trial.coeff_lo) & (c <= trial.coeff_hi)))


def fill_off_disk(image: np.ndarray, x: InfillInput) -> np.ndarray:
    """Off-disk pixels hold a known constant (PrepInfo.fill), whatever was lost."""
    if x.valid is None:
        return image
    fill = (x.trial.meta.get("prep") or {}).get("fill", 0) if x.trial is not None else 0
    return np.where(x.mask & ~x.valid, fill, image)


class ConsistentWrapper:
    """Run a method on the lost pixels, then project its output onto the received data.

    Use it with ``mask="mask_uncertain"``: the projection changes every pixel
    that depends on an inexact coefficient, and :func:`run` would otherwise
    restore part of them.
    """

    def __init__(self, method):
        self.method = method
        self.name = method.name + "+proj"

    def __call__(self, x: InfillInput) -> np.ndarray:
        if x.trial is None:
            raise ValueError("the consistency projection needs the decoder state (InfillInput.trial)")
        lost = x.with_mask("mask_lost")
        est = np.where(lost.mask, self.method(lost), x.damaged) if lost.mask.any() else x.damaged
        full = replace(x, mask=x.trial.mask_uncertain)
        return project_consistent(fill_off_disk(est, full), x.trial).astype(np.float64)
