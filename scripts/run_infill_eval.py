"""Evaluate infill methods on the PMI-like sequences.

For every product: simulate the transmission of all frames (one continuous
packet stream through the channel), save the trials, run each method on every
damaged frame, and write one CSV row per (product, frame, method, region).

Regions (--mask): "lost" = pixels that depend on a lost block (as in phase 1),
"truncated" = pixels that only depend on truncated coefficients, "uncertain" =
both; "all" reports the three. --methods takes names or the presets phase1
(default), core and all. cstr_pnp+coupling is in no preset: it runs BM4D about
7 times as often as cstr_pnp.

Examples:
    python scripts/run_infill_eval.py --data data/raw/pmi_like_1as --loss 0.01 --burst 5 --name my_run
    python scripts/run_infill_eval.py --methods core --mask all --name phase2_dev
"""

import argparse
import csv
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PERIOD = {"bazi": 180.0}          # wrap errors of the ambiguous azimuth
PRODUCTS = ["icnt", "blos", "vlos", "bmag", "binc", "bazi"]
MAGNETIC = ["blos", "bmag", "binc", "bazi"]
STRONG_BT = 300.0                 # G; the azimuth is also scored above this transverse field
DISK = 0.98                       # rmse_disk: pixels within this fraction of the solar radius
PROTECTED = {"pmi_1as_ge1"}       # phase-1 results: never overwritten
FIELDS = ["product", "frame", "method", "region", "n_pixels", "pixels_frac", "rmse", "mae", "max_abs", "bias",
          "psnr", "ssim_bbox", "std_ratio", "unsigned_flux_rel_err", "rmse_disk", "n_disk", "rmse_strong", "n_strong", "pil_length",
          "pil_length_true", "pil_f1", "ps_log_rms", "ps_high_ratio", "consistent", "seconds"]
REGIONS = {"lost": ["lost"], "uncertain": ["uncertain"], "truncated": ["truncated"],
           "all": ["lost", "truncated", "uncertain"]}
PHASE1 = ["biharmonic", "fse", "previous_frame", "dmve"]
CORE = ["decoder"] + PHASE1 + ["biharmonic+proj", "fse+proj", "dmve+proj", "dmve_derot", "dmve_derot+proj",
                               "mc3dfse", "mc3dfse+proj", "cstr_tv", "cstr_tv_corr", "cstr_tv_past", "cstr_tv+coupling"]
PRESETS = {"phase1": PHASE1, "core": CORE, "all": CORE + ["halrtc", "cstr_pnp"]}


def methods():
    """name -> (method, needs, mask, past only).

    needs: None (spatial), "past" or "any" reference. mask: "mask_lost" for methods that fill
    pixels, "mask_uncertain" for those that use the received coefficients."""
    from hmi_infill.infill import (CSTR, DMVE, FSE, MC3DFSE, Biharmonic, ConsistentWrapper, HaLRTC,
                                   PreviousFrame, ZeroFill)
    L, U = "mask_lost", "mask_uncertain"
    m = {"decoder": (ZeroFill(), None, L, False),
         "biharmonic": (Biharmonic(), None, L, False), "fse": (FSE(), None, L, False),
         "previous_frame": (PreviousFrame(), "past", L, False), "dmve": (DMVE(), "any", L, False),
         "dmve_derot": (DMVE(derotate=True), "any", L, False), "mc3dfse": (MC3DFSE(), "any", L, False),
         "halrtc": (HaLRTC(), "any", L, False)}
    for n in ("biharmonic", "fse", "dmve", "dmve_derot", "mc3dfse"):
        m[n + "+proj"] = (ConsistentWrapper(m[n][0]), m[n][1], U, False)
    m["cstr_tv"] = (CSTR(), "any", U, False)
    m["cstr_tv_corr"] = (CSTR(temporal="correlated"), "any", U, False)
    m["cstr_tv_past"] = (CSTR(), "past", U, True)
    m["cstr_pnp"] = (CSTR(prior="pnp"), "any", U, False)
    return m


def coupled_methods():
    from hmi_infill.infill import CSTR, CoupledCSTR
    return {"cstr_tv+coupling": CoupledCSTR(), "cstr_pnp+coupling": CoupledCSTR(CSTR(prior="pnp"))}


COUPLED_NAMES = ("cstr_tv+coupling", "cstr_pnp+coupling")


# ---- simulation ---------------------------------------------------------------

def list_files(a):
    files = {p: sorted(Path(a["data"], p).glob("*.fits"))[: a["frames"]] for p in a["products"]}
    for p, fs in files.items():
        if not fs:
            raise SystemExit(f"no FITS files in {Path(a['data'], p)}")
    return files


def load_product(f, product):
    """(integer image, valid mask, meta needed by the methods)"""
    from hmi_infill import prep
    from hmi_infill.geometry import DiskWCS
    q, valid, info, header = prep.load_hmi_int(f)
    period = PERIOD.get(product)
    return q, valid, {"prep": info.to_dict(), "product": product, "source": str(f),
                      "period": period / info.scale if period else None,
                      "wcs": DiskWCS.from_header(header).to_dict()}


def channel_of(a):
    from hmi_infill.channel import Bernoulli, GilbertElliott
    return Bernoulli(a["loss"]) if a["burst"] <= 1 else GilbertElliott.from_mean(a["loss"], a["burst"])


def simulate_product(job):
    from hmi_infill.ccsds122 import CodecParams
    from hmi_infill.pipeline import simulate_sequence

    product, a = job
    loaded = [load_product(f, product) for f in list_files(a)[product]]
    # different seed per product so that losses are independent between products
    seed = a["seed"] + sum(map(ord, product))
    trials = simulate_sequence([l[0] for l in loaded], codec=CodecParams(a["segment_blocks"]), channel=channel_of(a),
                               seed=seed, max_packet_len=a["packet_len"], valid=[l[1] for l in loaded])
    for i, (t, l) in enumerate(zip(trials, loaded)):
        t.meta.update(l[2])
        t.save(Path(a["out"], product, f"frame_{i:02d}"))
    return [(product, i, summary(t)) for i, t in enumerate(trials)]


def simulate_multiplexed(a):
    from hmi_infill.ccsds122 import CodecParams
    from hmi_infill.pipeline import simulate_products

    files = list_files(a)
    n = min(map(len, files.values()))
    out = []
    for p, i, t in simulate_products(lambda p, i: load_product(files[p][i], p), n, a["products"],
                                     codec=CodecParams(a["segment_blocks"]), channel=channel_of(a), seed=a["seed"],
                                     max_packet_len=a["packet_len"]):
        t.save(Path(a["out"], p, f"frame_{i:02d}"))
        out.append((p, i, summary(t)))
    return out


def summary(t):
    return {"lost": t.meta["blocks_lost"], "truncated": t.meta["blocks_truncated"]}


# ---- evaluation ------------------------------------------------------------------

def problem(a, product, i, n_frames, n_future=None):
    """InfillInput of one frame, reading only the trials it needs."""
    from hmi_infill.infill import InfillInput
    from hmi_infill.pipeline import Trial
    n_future = a["n_future"] if n_future is None else n_future
    i0, i1 = max(i - a["n_past"], 0), min(i + n_future, n_frames - 1)
    trials = [Trial.load(Path(a["out"], product, f"frame_{j:02d}")) for j in range(i0, i1 + 1)]
    return InfillInput.from_trials(trials, i - i0, a["n_past"], n_future, mask="mask_lost")


def strong_field(a, i):
    """Pixels of frame i with a transverse field above STRONG_BT, from the true vector field."""
    from hmi_infill import prep
    dirs = [sorted(Path(a["data"], p).glob("*.fits")) for p in ("bmag", "binc")]
    if not all(dirs):
        return None
    b, inc = (prep.load_fits(d[i])[0] for d in dirs)
    with np.errstate(invalid="ignore"):
        return b * np.abs(np.sin(np.deg2rad(inc))) > STRONG_BT


def on_disk(t):
    """Pixels well inside the limb. HMI has isolated field spikes of 1000-2000 G at and beyond
    the limb, different in every frame, which can dominate the RMSE of the whole image."""
    from hmi_infill.geometry.derotate import as_wcs
    w = as_wcs(t.meta["wcs"])
    y, x = np.ogrid[: t.truth.shape[0], : t.truth.shape[1]]
    return (x - w.x0) ** 2 + (y - w.y0) ** 2 < (DISK * w.r) ** 2


def wrapped_rmse(e, period):
    e = (e + period / 2) % period - period / 2 if period else e
    return float(np.sqrt(np.mean(e ** 2)))


def score(a, product, i, name, est, t, dt, strong):
    from hmi_infill.infill import is_consistent
    from hmi_infill.metrics import evaluate, pil_metrics, spectrum_metrics
    scale, period = t.meta["prep"]["scale"], PERIOD.get(product)
    masks = {"lost": t.mask_lost, "uncertain": t.mask_uncertain, "truncated": t.mask_uncertain & ~t.mask_lost}
    rows, ok, disk = [], int(is_consistent(est, t)), on_disk(t)
    for region in REGIONS[a["mask"]]:
        m = masks[region]
        r = evaluate(est, t.truth, m, valid=t.valid, scale=scale, period=period)
        if r["n_pixels"] == 0:
            continue
        s = m & t.valid & disk
        r["n_disk"] = int(s.sum())
        if s.any():
            r["rmse_disk"] = wrapped_rmse((est - t.truth)[s] * scale, period)
        if strong is not None and (m & t.valid & strong).any():
            s = m & t.valid & strong
            r |= {"rmse_strong": wrapped_rmse((est - t.truth)[s] * scale, period), "n_strong": int(s.sum())}
        if a["mask"] != "lost":                              # extra diagnostics of phase 2
            if product == "blos":
                r |= pil_metrics(est, t.truth, m, t.valid, scale)
            if not period:
                r |= spectrum_metrics(est, t.truth, m, t.valid)
        rows.append({"product": product, "frame": i, "method": name, "region": region, "seconds": dt,
                     "pixels_frac": float((m & t.valid).sum() / t.valid.sum()), "consistent": ok,
                     **{k: r[k] for k in FIELDS if k in r}})
    return rows


def evaluate_frame(job):
    from hmi_infill.infill import run
    product, i, n_frames, a = job
    x = problem(a, product, i, n_frames)
    t = x.trial
    strong = strong_field(a, i) if product == "bazi" else None
    table, rows = methods(), []
    for name in (n for n in a["methods"] if n in table):
        m, needs, mask, past_only = table[name]
        y = problem(a, product, i, n_frames, n_future=0) if past_only else x
        y = y.with_mask(mask)
        if (needs == "past" and not y.past) or (needs == "any" and not (y.past or y.future)):
            continue
        y.cache.clear()                                       # time every method from scratch
        t0 = time.time()
        est = run(m, y) if y.mask.any() else y.damaged.astype(np.float64)
        rows += score(a, product, i, name, est, t, time.time() - t0, strong)
    print(f"{product} frame {i}: done ({t.meta['blocks_lost']} blocks lost)", flush=True)
    return rows


def evaluate_coupled(job):
    _, i, n_frames, a = job
    X = {p: problem(a, p, i, n_frames).with_mask("mask_uncertain") for p in MAGNETIC if p in a["products"]}
    table, rows = coupled_methods(), []
    for name in (n for n in a["methods"] if n in table):
        for x in X.values():
            x.cache.clear()
        t0 = time.time()
        out = table[name](X)
        dt = (time.time() - t0) / len(X)                      # per product
        for p, est in out.items():
            t = X[p].trial
            if (t.meta["blocks_lost"] or a["mask"] != "lost") and (X[p].past or X[p].future):
                rows += score(a, p, i, name, est, t, dt, strong_field(a, i) if p == "bazi" else None)
    print(f"coupled products, frame {i}: done", flush=True)
    return rows


def _evaluate(job):
    rows = evaluate_coupled(job) if job[0] == "coupled" else evaluate_frame(job)
    Path(job[3]["out"], "_done", f"{job[0]}_{job[1]:02d}").touch()      # for scripts/eval_status.py
    return rows


def run_evaluation(a: dict) -> Path:
    """Run one scenario. `a`: the parsed command line as a dict. Returns the CSV path."""
    csv_path = Path("results") / f"{a['name']}.csv"
    if csv_path.exists() and (a["name"] in PROTECTED or not a["overwrite"]):
        raise SystemExit(f"{csv_path} exists" + (" and is protected (phase-1 results): use another --name"
                                                 if a["name"] in PROTECTED else ": use another --name or --overwrite"))
    names = [n for m in a["methods"] for n in PRESETS.get(m, [m])]
    unknown = set(names) - set(methods()) - set(COUPLED_NAMES)
    if unknown:
        raise SystemExit(f"unknown methods: {sorted(unknown)}")
    a = a | {"out": f"trials/{a['name']}", "methods": list(dict.fromkeys(names))}
    done = Path(a["out"], "_done")
    shutil.rmtree(done, ignore_errors=True)
    done.mkdir(parents=True)
    progress = {"started": time.time(), "frames": sum(map(len, list_files(a).values())), "jobs": None}
    Path(a["out"], "progress.json").write_text(json.dumps(progress))
    csv_path.parent.mkdir(exist_ok=True)

    with ProcessPoolExecutor(min(a["sim_workers"] or a["workers"], a["workers"])) as ex:
        if a["correlated_loss"]:
            status = ex.submit(simulate_multiplexed, a).result()
        else:
            status = [s for r in ex.map(simulate_product, [(p, a) for p in a["products"]]) for s in r]
    with ProcessPoolExecutor(a["workers"]) as ex:
        n_frames = {p: sum(q == p for q, _, _ in status) for p in a["products"]}
        hit = [(p, i) for p, i, s in status if s["lost"] or (a["mask"] != "lost" and s["truncated"])]
        jobs = [(p, i, n_frames[p], a) for p, i in hit]
        if any(n in COUPLED_NAMES for n in a["methods"]):
            n = min(n_frames[p] for p in n_frames)
            jobs += [("coupled", i, n, a) for i in sorted({i for p, i in hit if p in MAGNETIC and i < n})]
        Path(a["out"], "progress.json").write_text(json.dumps(progress | {"jobs": len(jobs), "eval": time.time()}))
        rows = [r for rs in ex.map(_evaluate, jobs) for r in rs]
    order = {m: k for k, m in enumerate(a["methods"])}
    rows.sort(key=lambda r: (a["products"].index(r["product"]), r["frame"], order[r["method"]]))

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    if a["discard_trials"]:
        shutil.rmtree(a["out"])

    print(f"\nwrote {csv_path}: {len(rows)} rows")
    for region in REGIONS[a["mask"]]:
        print(f"\nmedian RMSE in physical units, {region} pixels")
        print(f"{'method':20s} " + " ".join(f"{p:>10s}" for p in a["products"]))
        for m in a["methods"]:
            v = [[r["rmse"] for r in rows if (r["product"], r["method"], r["region"]) == (p, m, region)]
                 for p in a["products"]]
            print(f"{m:20s} " + " ".join(f"{np.median(q) if q else np.nan:10.3f}" for q in v))
    return csv_path


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/raw/pmi_like_1as")
    ap.add_argument("--products", nargs="+", default=PRODUCTS, choices=PRODUCTS)
    ap.add_argument("--methods", nargs="+", default=["phase1"], help="method names or presets: phase1, core, all")
    ap.add_argument("--mask", choices=list(REGIONS), default="lost", help="region(s) in which errors are reported")
    ap.add_argument("--correlated-loss", action="store_true",
                    help="send the products of each time step back-to-back in one packet stream")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--loss", type=float, default=0.01)
    ap.add_argument("--burst", type=float, default=5.0)
    ap.add_argument("--segment-blocks", type=int, default=256)
    ap.add_argument("--packet-len", type=int, default=1024)
    ap.add_argument("--n-past", type=int, default=3)
    ap.add_argument("--n-future", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sim-workers", type=int, default=None,
                    help="workers for the simulation (default: --workers); each holds a whole product, about 5 GB")
    ap.add_argument("--name", required=True)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing CSV of that name")
    ap.add_argument("--discard-trials", action="store_true", help="delete trials/<name> when done")
    return ap


if __name__ == "__main__":
    run_evaluation(vars(parser().parse_args()))
