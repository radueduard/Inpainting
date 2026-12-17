"""Common interface for infill methods.

Every method is a callable taking an :class:`InfillInput` and returning the
filled image (same shape as ``damaged``). Methods may only change pixels
inside ``mask``; :func:`run` enforces this.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from ..pipeline import Trial


@dataclass
class InfillInput:
    damaged: np.ndarray                  # decoded image with holes
    mask: np.ndarray                     # pixels to fill (True)
    valid: np.ndarray | None = None      # on-disk pixels (None = all)
    trial: Trial | None = None           # full decoder output (bounds, bit-planes, ...)
    past: list[np.ndarray] = field(default_factory=list)    # t-1, t-2, ... (nearest first)
    future: list[np.ndarray] = field(default_factory=list)  # t+1, ... (nearest first)
    past_masks: list[np.ndarray] = field(default_factory=list)
    future_masks: list[np.ndarray] = field(default_factory=list)
    past_trials: list[Trial] = field(default_factory=list)    # decoder state of the references
    future_trials: list[Trial] = field(default_factory=list)
    wcs: dict | None = None              # pointing and time (geometry.DiskWCS, as dict or object)
    past_wcs: list = field(default_factory=list)
    future_wcs: list = field(default_factory=list)
    product: str | None = None           # "icnt", "blos", ... (selects the disk-fixed background)
    period: float | None = None          # in image units, for angles (180 deg for the azimuth)
    cache: dict = field(default_factory=dict, repr=False)     # aligned references, shared by methods

    @classmethod
    def from_trials(cls, trials: list[Trial], index: int, n_past: int = 3, n_future: int = 0,
                    mask: str = "mask_lost") -> "InfillInput":
        """Build the input for frame `index` of a sequence, using damaged
        neighbouring frames as references (they suffered their own losses)."""
        t = trials[index]
        past = [trials[j] for j in range(index - 1, max(index - 1 - n_past, -1), -1)]
        fut = [trials[j] for j in range(index + 1, min(index + 1 + n_future, len(trials)))]
        return cls(
            damaged=t.damaged, mask=getattr(t, mask), valid=t.valid, trial=t,
            past=[p.damaged for p in past], future=[f.damaged for f in fut],
            past_masks=[getattr(p, mask) for p in past],
            future_masks=[getattr(f, mask) for f in fut],
            past_trials=past, future_trials=fut,
            wcs=t.meta.get("wcs"), past_wcs=[p.meta.get("wcs") for p in past],
            future_wcs=[f.meta.get("wcs") for f in fut],
            product=t.meta.get("product"), period=t.meta.get("period"),
        )

    def with_mask(self, mask: str) -> "InfillInput":
        """The same problem with another decoder mask ("mask_lost", "mask_uncertain")."""
        if self.trial is None:
            return self
        return replace(self, mask=getattr(self.trial, mask),
                       past_masks=[getattr(t, mask) for t in self.past_trials],
                       future_masks=[getattr(t, mask) for t in self.future_trials])

    def references(self, truncated_ok: bool = True) -> list[tuple[int, np.ndarray, np.ndarray, dict | None]]:
        """(time offset, image, hole mask, wcs) of every reference, past first, nearest first.

        Pixels that were only truncated count as holes if `truncated_ok` is False
        (and the decoder state of the references is known)."""
        out = []
        for sign, imgs, masks, trials, wcs in (
                (-1, self.past, self.past_masks, self.past_trials, self.past_wcs),
                (1, self.future, self.future_masks, self.future_trials, self.future_wcs)):
            for i, img in enumerate(imgs):
                m = masks[i]
                if trials:
                    m = trials[i].mask_lost if truncated_ok else trials[i].mask_uncertain
                out.append((sign * (i + 1), img, m, wcs[i] if wcs else None))
        return out


class InfillMethod(Protocol):
    name: str

    def __call__(self, x: InfillInput) -> np.ndarray: ...


def run(method: InfillMethod, x: InfillInput) -> np.ndarray:
    out = np.asarray(method(x), dtype=np.float64)
    return np.where(x.mask, out, x.damaged)
