"""Consistency projection, MC-3D-FSE, CSTR and the coupling between products."""

import numpy as np
import pytest

from hmi_infill import prep
from hmi_infill.ccsds122 import CodecParams, encode
from hmi_infill.channel import NoLoss
from hmi_infill.infill import (CSTR, DMVE, FSE, MC3DFSE, ConsistentWrapper, CoupledCSTR, HaLRTC, InfillInput,
                               Laplace, fill_azimuth, fit_los, is_consistent, project_consistent, run)
from hmi_infill.infill.mc3dfse import extrapolate_volume
from hmi_infill.infill.solver import boxes_around, crop_coeffs, solve_box
from hmi_infill.metrics import pil_metrics, spectrum_metrics
from hmi_infill.pipeline import simulate


def rmse(est, t, p, mask=None):
    e = (est - t.truth)[(t.mask_lost if mask is None else mask) & t.valid] * prep.PRODUCT_SCALE[p]
    if p == "bazi":
        e = (e + 90) % 180 - 90
    return np.sqrt(np.mean(e ** 2))


def damaged(trials, mask="mask_uncertain"):
    for i, t in enumerate(trials):
        if (t.mask_lost & t.valid).any() and i:
            yield t, InfillInput.from_trials(trials, i, 3, 1, mask=mask)


def mean_rmse(trials, p, method, mask="mask_uncertain"):
    return np.mean([rmse(run(method, x), t, p) for t, x in damaged(trials, mask)])


# ---- consistency projection ----------------------------------------------

def test_projection_is_consistent_and_keeps_the_truth(pmi_trials):
    for p, ts in pmi_trials.items():
        for t in ts:
            assert np.array_equal(project_consistent(t.truth, t), t.truth)
            noise = np.random.default_rng(0).normal(0, 50, t.truth.shape)
            out = project_consistent(t.damaged + noise, t)
            assert is_consistent(out, t)
            assert np.array_equal(out[~t.mask_uncertain], t.truth[~t.mask_uncertain])


@pytest.mark.parametrize("method", [Laplace(), FSE(n_iter=50), DMVE()])
def test_wrapper_output_survives_run_and_improves(pmi_trials, method):
    for p in ("blos", "icnt"):
        for t, x in damaged(pmi_trials[p]):
            out = run(ConsistentWrapper(method), x)
            assert is_consistent(out, t)
            plain = run(method, x.with_mask("mask_lost"))
            assert rmse(out, t, p) < rmse(plain, t, p)


def test_reencoding_reproduces_the_received_segments(pmi_trials):
    t = next(t for t in pmi_trials["bmag"] if t.meta["segments_lost"])
    segs = encode(project_consistent(t.damaged, t).astype(np.int64), CodecParams(32)).segments
    truth = encode(t.original, CodecParams(32)).segments
    status = t.block_status.max(axis=1)                         # one segment per block row here
    assert all(a == b for a, b, s in zip(segs, truth, status) if s == 0)


# ---- methods ---------------------------------------------------------------

def test_phase1_dmve_is_unchanged_by_the_new_fields(pmi_trials):
    """Same output with and without pointing: derotation is opt-in."""
    t, x = next(damaged(pmi_trials["blos"], "mask_lost"))
    bare = InfillInput(x.damaged, x.mask, x.valid, past=x.past, future=x.future, past_masks=x.past_masks,
                       future_masks=x.future_masks)
    assert np.array_equal(run(DMVE(), x), run(DMVE(), bare))


def test_derotated_dmve_beats_plain(pmi_trials):
    for p in ("blos", "bmag"):
        assert (mean_rmse(pmi_trials[p], p, DMVE(derotate=True), "mask_lost")
                < mean_rmse(pmi_trials[p], p, DMVE(), "mask_lost"))


def test_fse3_recovers_a_sparse_volume():
    T, M, N = 5, 32, 32
    t, y, x = np.mgrid[:T, :M, :N]
    f = 3 * np.cos(2 * np.pi * (t / T + 3 * y / M + 2 * x / N)) + np.sin(2 * np.pi * 5 * x / N) + 0.5
    w = np.ones(f.shape)
    w[2, 12:20] = 0
    g = extrapolate_volume(f, w, n_iter=200)
    assert np.sqrt(np.mean((g - f)[2, 12:20] ** 2)) < 0.02 * f.std()


def test_mc3dfse_beats_fse(pmi_trials):
    for p in ("blos", "bmag"):
        assert (mean_rmse(pmi_trials[p], p, MC3DFSE(), "mask_lost")
                < mean_rmse(pmi_trials[p], p, FSE(), "mask_lost"))


def test_lowrank_completes_a_low_rank_tensor():
    from hmi_infill.infill.lowrank import halrtc
    rng = np.random.default_rng(0)
    T = np.einsum("ar,br,cr->abc", *(rng.normal(size=(n, 2)) for n in (30, 40, 5)))
    known = np.ones(T.shape, bool)
    known[12:18, :, 2] = False
    out = halrtc(T, known, 200)
    assert np.sqrt(np.mean((out - T)[~known] ** 2)) < 0.1 * T.std()
    assert HaLRTC().name == "halrtc"


# ---- solver ------------------------------------------------------------------

def test_boxes_are_disjoint_aligned_and_cover():
    m = np.zeros((256, 256), bool)
    m[40:60, 10:200] = m[100:110, 180:250] = m[70:80, :30] = True
    boxes = boxes_around(m, 16)
    cover = np.zeros(m.shape, int)
    for y0, y1, x0, x1 in boxes:
        assert all(v % 8 == 0 for v in (y0, y1, x0, x1))
        cover[y0:y1, x0:x1] += 1
    assert cover.max() == 1 and cover[m].all()


def test_box_synthesis_equals_full_synthesis():
    from hmi_infill.ccsds122 import dwt
    from hmi_infill.ccsds122.blocks import from_blocks
    from hmi_infill.ccsds122.dwt_linear import inverse_lin
    b = np.zeros((32 * 32, 64))
    b[10 * 32 + 5: 10 * 32 + 20] = np.random.default_rng(0).normal(size=(15, 64))
    c = from_blocks(b, (256, 256))
    full = inverse_lin(c)
    (box,) = boxes_around(dwt.support(c != 0), 16)
    part = np.zeros_like(full)
    part[box[0]:box[1], box[2]:box[3]] = inverse_lin(crop_coeffs(c, box))
    assert np.allclose(part, full, atol=1e-12)


def test_solver_reaches_the_constrained_optimum():
    """Without TV and in the pixel domain the solution is known: the clipped target."""
    rng = np.random.default_rng(0)
    t, q = rng.normal(0, 3, (16, 16)), rng.uniform(0.1, 10, (16, 16))
    z = np.zeros((16, 16))
    d, hist = solve_box(z, z - 1, z + 2, z, t, q, z, z + 1, z == 0, n_iter=300, tol=0, wavelet=False)
    assert np.allclose(d, np.clip(t, -1, 2), atol=1e-6)


def test_cstr_is_monotone_consistent_and_better(pmi_trials):
    for p in ("blos", "bmag", "icnt"):
        cstr, a, b = CSTR(), [], []
        for t, x in damaged(pmi_trials[p]):
            out = run(cstr, x)
            assert is_consistent(out, t)
            assert np.array_equal(out[~t.mask_uncertain], t.truth[~t.mask_uncertain])
            for h in cstr.history:
                assert len(h) > 2 and np.all(np.diff(h) <= 0)
            a.append(rmse(out, t, p))
            b.append(rmse(run(ConsistentWrapper(MC3DFSE()), x), t, p))
        assert np.mean(a) < np.mean(b)


def test_interval_prior_protects_truncated_pixels(pmi_trials):
    """Where data are only truncated, CSTR must not lose to the decoder's midpoint."""
    ts = pmi_trials["bmag"]
    mid, bare, full = [], [], []
    for t, x in damaged(ts):
        only = t.mask_uncertain & ~t.mask_lost
        if (only & t.valid).any():
            mid.append(rmse(t.damaged, t, "bmag", only))
            bare.append(rmse(run(CSTR(interval_prior=0), x), t, "bmag", only))
            full.append(rmse(run(CSTR(), x), t, "bmag", only))
    assert np.mean(full) < np.mean(bare) and np.mean(full) < 1.05 * np.mean(mid)


def test_cstr_past_only_and_nothing_to_do(pmi_trials):
    ts = pmi_trials["blos"]
    i = next(i for i, t in enumerate(ts) if i and t.meta["blocks_lost"])
    assert is_consistent(run(CSTR(), InfillInput.from_trials(ts, i, 3, 0, "mask_uncertain")), ts[i])
    q = ts[0].original
    clean = simulate(q, codec=CodecParams(32), channel=NoLoss(), valid=ts[0].valid)
    assert np.array_equal(run(CSTR(), InfillInput.from_trials([clean], 0, mask="mask_uncertain")), q)


def test_pnp_runs_and_is_consistent(pmi_trials):
    pytest.importorskip("bm4d")
    t, x = next(damaged(pmi_trials["blos"]))
    solver = CSTR(prior="pnp", n_admm=1, n_iter=15)
    assert is_consistent(run(solver, x), t)


# ---- coupling -----------------------------------------------------------------

def test_fit_los_recovers_the_identity():
    rng = np.random.default_rng(0)
    bz = np.where(rng.random(50_000) < 0.2, rng.normal(0, 800, 50_000), rng.normal(0, 10, 50_000))
    bt = np.abs(rng.normal(0, 100, 50_000))
    bl = bz + rng.normal(0, 12, bz.size)
    f = fit_los(1.05 * bz + 2 + rng.normal(0, 6, bz.size), np.hypot(bl, bt), np.rad2deg(np.arctan2(bt, bl)),
                np.ones(bz.size, bool))
    assert f.a == pytest.approx(1.05, abs=0.01) and f.b == pytest.approx(2, abs=0.5)
    assert f.s == pytest.approx(np.hypot(6, 1.05 * 12), rel=0.1)


@pytest.mark.parametrize("n_strong", [0, 12, 2000])
def test_los_slope_is_not_diluted_by_noise(n_strong):
    """A frame whose active regions are damaged has few strong fields left to fit the slope on."""
    rng = np.random.default_rng(0)
    b = np.abs(rng.normal(0, 10, 5000))
    b[:n_strong] = rng.uniform(800, 2500, n_strong)
    inc = np.rad2deg(np.arccos(rng.uniform(-1, 1, b.size)))
    blos = b * np.cos(np.deg2rad(inc)) + rng.normal(0, 10, b.size)
    noisy = np.abs(b + rng.normal(0, 10, b.size))
    assert fit_los(blos, noisy, inc, np.ones(b.size, bool)).a == pytest.approx(1.0, abs=0.04)


def test_coupling_improves_the_magnetic_products(pmi_trials):
    gain = {"blos": [], "bmag": [], "binc": []}
    for i in range(1, 5):
        X = {p: InfillInput.from_trials(pmi_trials[p], i, 3, 1, "mask_uncertain")
             for p in ("blos", "bmag", "binc", "bazi")}
        solo = {p: CSTR().solve(X[p]) for p in gain}
        out = CoupledCSTR()(X, start=solo)
        for p in X:
            assert is_consistent(out[p], pmi_trials[p][i])
        for p in gain:
            t = pmi_trials[p][i]
            if (t.mask_lost & t.valid).any():
                gain[p].append((rmse(out[p], t, p), rmse(solo[p], t, p)))
    for p, v in gain.items():
        assert v and np.mean([a for a, _ in v]) < np.mean([b for _, b in v]), p


def test_azimuth_fill_handles_the_180_degree_wrap():
    """A field direction that straddles 0/180 deg must not be filled with 90 deg."""
    rng = np.random.default_rng(0)
    psi = np.mod(rng.normal(0, 4, (64, 64)), 180) * 100
    m = np.zeros(psi.shape, bool)
    m[28:36] = True
    x = InfillInput(np.where(m, 0, psi), m, period=18000.0, product="bazi")
    e = fill_azimuth(x, CSTR(detrend=False))[m] / 100
    e = (e + 90) % 180 - 90
    assert np.sqrt(np.mean(e ** 2)) < 8


# ---- metrics --------------------------------------------------------------------

def test_physical_metrics():
    y, x = np.mgrid[:128, :128]
    b = 800 * np.tanh((x - 64) / 3.0)
    m = np.zeros(b.shape, bool)
    m[40:88] = True
    r = pil_metrics(b, b, m)
    assert r["pil_length"] == r["pil_length_true"] == 48 and r["pil_f1"] == 1
    assert pil_metrics(np.abs(b), b, m)["pil_f1"] == 0
    noise = np.random.default_rng(0).normal(size=b.shape)
    assert spectrum_metrics(noise, noise, m)["ps_log_rms"] == 0
    assert spectrum_metrics(0.5 * noise, noise, m)["ps_high_ratio"] == pytest.approx(0.25)
