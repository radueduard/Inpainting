"""Grid search of the two CSTR weights, mu and tv, on a few development frames.

Only for the development sequence (AR 13664, May 2024). Uses the trials saved by
run_infill_eval.py. Writes one CSV row per (product, frame, variant, mu, tv) with
the RMSE inside 0.98 solar radii in the lost and the truncated-only pixels, and
prints the geometric-mean ratio to the weights used before tuning (mu=1, tv=0.25).

With --coupled the same is done for the joint solution of the magnetic products,
where mu also sets the balance between the references and the coupling.

    python scripts/tune_cstr.py --trials p2_core_default --name tune_mu_tv
    python scripts/tune_cstr.py --trials p2_core_default --name tune_coupled --coupled --workers 4
"""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import run_infill_eval as ev

FRAMES = [5, 12, 19, 26]
MU = [0.25, 0.5, 1.0, 2.0, 4.0]
TV = [0.03, 0.1, 0.25, 0.5]
VARIANTS = ["fixed", "correlated"]
COUPLED_GRID = [("fixed", 0.25, 0.1), ("fixed", 0.5, 0.1), ("fixed", 0.5, 0.25), ("fixed", 1.0, 0.1),
                ("fixed", 1.0, 0.25), ("fixed", 2.0, 0.25), ("correlated", 0.5, 0.1), ("correlated", 1.0, 0.25)]


def tune(job):
    from hmi_infill.infill import CSTR
    product, i, a = job
    n = len(list(Path(a["out"], product).glob("frame_*")))
    x = ev.problem(a, product, i, n).with_mask("mask_uncertain")
    t = x.trial
    scale, period, disk = t.meta["prep"]["scale"], ev.PERIOD.get(product), ev.on_disk(t) & t.valid
    masks = {"lost": t.mask_lost & disk, "truncated": t.mask_uncertain & ~t.mask_lost & disk}
    if not x.mask.any():
        return []
    init, rows = CSTR().initial(x), []                    # the start does not depend on mu and tv
    for var, mu, tv in itertools.product(VARIANTS, MU, TV):
        est = CSTR(mu=mu, tv=tv, temporal=var).solve(x, init=init)
        rows.append({"product": product, "frame": i, "variant": var, "mu": mu, "tv": tv,
                     **{k: ev.wrapped_rmse((est - t.truth)[m] * scale, period) if m.any() else np.nan
                        for k, m in masks.items()}})
    print(product, i, "done", flush=True)
    return rows


def tune_coupled(job):
    from hmi_infill.infill import CSTR, CoupledCSTR
    _, i, a = job
    n = len(list(Path(a["out"], "blos").glob("frame_*")))
    X = {p: ev.problem(a, p, i, n).with_mask("mask_uncertain") for p in ev.MAGNETIC}
    strong, rows = ev.strong_field(a, i), []
    for var, mu, tv in COUPLED_GRID:
        out = CoupledCSTR(CSTR(mu=mu, tv=tv, temporal=var))(X)
        for p, est in out.items():
            t = X[p].trial
            scale, period, disk = t.meta["prep"]["scale"], ev.PERIOD.get(p), ev.on_disk(t) & t.valid
            masks = {"lost": t.mask_lost & disk, "truncated": t.mask_uncertain & ~t.mask_lost & disk}
            if p == "bazi":
                masks["lost_strong"] = masks["lost"] & strong
            rows.append({"product": p, "frame": i, "variant": var, "mu": mu, "tv": tv,
                         **{k: ev.wrapped_rmse((est - t.truth)[m] * scale, period) if m.any() else np.nan
                            for k, m in masks.items()}})
        print(i, var, mu, tv, "done", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", required=True, help="name of the run whose trials are used")
    ap.add_argument("--frames", type=int, nargs="+", default=FRAMES)
    ap.add_argument("--coupled", action="store_true")
    ap.add_argument("--data", default="data/raw/pmi_like_1as", help="for the strong-field mask (--coupled)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    out = Path("results", f"{args.name}.csv")
    if out.exists():
        raise SystemExit(f"{out} exists: use another --name")
    a = {"out": f"trials/{args.trials}", "n_past": 3, "n_future": 1, "data": args.data}
    jobs = [(p, i, a) for p in (["coupled"] if args.coupled else ev.PRODUCTS) for i in args.frames]
    with ProcessPoolExecutor(args.workers) as ex:
        d = pd.DataFrame([r for rs in ex.map(tune_coupled if args.coupled else tune, jobs) for r in rs])
    regions = ["lost", "truncated"] + (["lost_strong"] if args.coupled else [])
    d.to_csv(out, index=False)
    key = ["product", "frame"]
    ref = d[(d.variant == "fixed") & (d.mu == 1.0) & (d.tv == 0.25)].set_index(key)[regions]
    r = np.log(d.set_index(key + ["variant", "mu", "tv"])[regions] / ref)
    for region in r:
        print(f"\n{region}: geometric-mean ratio to the untuned weights (fixed, mu=1, tv=0.25)")
        by = r[region].groupby(["variant", "mu", "tv", "product"]).mean().unstack()
        by["mean"] = by.mean(axis=1)
        print(np.exp(by).round(3).to_string())


if __name__ == "__main__":
    main()
