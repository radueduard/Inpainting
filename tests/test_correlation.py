import numpy as np
import pytest

from hmi_infill import prep
from hmi_infill.infill import CSTR, InfillInput, is_consistent, run
from hmi_infill.infill.correlation import lag_variograms, predict

OFFS = (-3, -2, -1, 1)


def _walk(noise=0.0, step=1.0, seed=0, n=96):
    """Random walk in time: the squared difference grows linearly with the time distance."""
    rng = np.random.default_rng(seed)
    f = np.cumsum(rng.normal(0, step, (5, n, n)), axis=0) + 100 * rng.normal(size=(n, n))
    return f + rng.normal(0, noise, f.shape) if noise else f


def _problem(f):
    hole = np.zeros(f.shape[1:], bool)
    hole[40:56] = True
    all_ok = np.ones(hole.shape, bool)
    refs = [(o, f[o + 3], all_ok) for o in OFFS]
    return (np.where(hole, 0.0, f[3]), ~hole), refs, hole


def test_variogram_is_measured_per_time_distance():
    cur, refs, _ = _problem(_walk())
    g = lag_variograms([(0, *cur)] + refs, 12)
    for lag in (1, 2, 3, 4):
        assert g[lag].mean() == pytest.approx(lag / 2, rel=0.15)


def test_prediction_uses_the_neighbours_of_a_random_walk():
    """The best prediction is the mean of the frames before and after, with error variance 1/2."""
    f = _walk()
    cur, refs, hole = _problem(f)
    t, v = predict(cur, refs, hole)
    assert np.mean((t - f[3])[hole] ** 2) == pytest.approx(0.5, rel=0.15)
    assert v[hole].mean() == pytest.approx(0.5, rel=0.25)
    assert np.mean((np.mean([r for _, r, _ in refs], 0) - f[3])[hole] ** 2) > 0.8
    assert np.isinf(v[~hole]).all()


def test_missing_references():
    f = _walk()
    cur, refs, hole = _problem(f)
    gone = np.ones(hole.shape, bool)
    gone[40:48] = False
    refs = [(o, np.where(gone, r, 1e9), gone) for o, r, _ in refs]
    t, v = predict(cur, refs, hole)
    assert np.isinf(v[40:48]).all() and np.abs(t).max() < 1e4
    assert np.isfinite(v[48:56]).all()


def test_active_region_is_not_pulled_to_the_quiet_sun():
    """A persistent strong feature is copied even if noisy pixels dominate the window."""
    rng = np.random.default_rng(1)
    noise = np.full((96, 96), 50.0)
    noise[44:52, 40:56] = 1.0
    level = np.where(noise < 2, 2000.0, 0.0)
    f = level + noise * rng.normal(size=(5, 96, 96))
    cur, refs, hole = _problem(f)
    t, _ = predict(cur, refs, hole)
    assert np.abs(t[44:52, 40:56] - 2000).max() < 10


def test_correlated_cstr_is_consistent_and_no_worse(pmi_trials):
    a, b = [], []
    for p in ("blos", "icnt", "bmag"):
        for i, t in enumerate(pmi_trials[p]):
            m = t.mask_lost & t.valid
            if not i or not m.any():
                continue
            x = InfillInput.from_trials(pmi_trials[p], i, 3, 1, mask="mask_uncertain")
            rms = []
            for c in (CSTR(temporal="correlated"), CSTR()):
                out = run(c, x)
                assert is_consistent(out, t)
                assert all(np.all(np.diff(h) <= 0) for h in c.history)
                rms.append(np.sqrt(np.mean((out - t.truth)[m] ** 2)) * prep.PRODUCT_SCALE[p])
            a.append(rms[0]); b.append(rms[1])
    assert np.median(np.array(a) / b) < 1.02
