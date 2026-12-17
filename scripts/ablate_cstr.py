"""What each component of CSTR is worth: switch one off at a time on development frames.

Uses the trials saved by run_infill_eval.py. Writes one CSV row per
(product, frame, variant) with the RMSE in the lost and the truncated-only
pixels, inside 0.98 solar radii and (lost_all) over the whole image.

    python scripts/ablate_cstr.py --trials p2_core_tuned --name ablation
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import run_infill_eval as ev

FRAMES = [2, 7, 10, 14, 17, 21, 24, 28]                  # none of those used by tune_cstr.py


def variants():
    from hmi_infill.infill import CSTR, FSE
    return {"full": CSTR(),
            "no_references": CSTR(mu=0.0, init=FSE()),               # spatial prior only
            "no_tv": CSTR(tv=0.0),
            "no_derotation": CSTR(),                      # references used where they are
            "no_detrend": CSTR(detrend=False),            # limb darkening / rotation profile kept in
            "no_interval_prior": CSTR(interval_prior=0.0),
            "reject_truncated_refs": CSTR(truncated_refs=False)}


def ablate(job):
    product, i, a = job
    n = len(list(Path(a["out"], product).glob("frame_*")))
    x = ev.problem(a, product, i, n).with_mask("mask_uncertain")
    t, rows = x.trial, []
    scale, period, disk = t.meta["prep"]["scale"], ev.PERIOD.get(product), ev.on_disk(t) & t.valid
    masks = {"lost": t.mask_lost & disk, "truncated": t.mask_uncertain & ~t.mask_lost & disk,
             "lost_all": t.mask_lost & t.valid}
    if not x.mask.any():
        return []
    for name, m in variants().items():
        y = x.with_mask("mask_uncertain")
        y.cache = {}
        if name == "no_derotation":
            y.wcs, y.past_wcs, y.future_wcs = None, [None] * len(y.past), [None] * len(y.future)
        est = m.solve(y)
        rows.append({"product": product, "frame": i, "variant": name,
                     **{k: ev.wrapped_rmse((est - t.truth)[q] * scale, period) if q.any() else np.nan
                        for k, q in masks.items()}})
    print(product, i, "done", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=FRAMES)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    out = Path("results", f"{args.name}.csv")
    if out.exists():
        raise SystemExit(f"{out} exists: use another --name")
    a = {"out": f"trials/{args.trials}", "n_past": 3, "n_future": 1}
    with ProcessPoolExecutor(args.workers) as ex:
        d = pd.DataFrame([r for rs in ex.map(ablate, [(p, i, a) for p in ev.PRODUCTS for i in args.frames])
                          for r in rs])
    d.to_csv(out, index=False)
    for region in ("lost", "truncated"):
        w = np.log(d.pivot_table(index=["product", "frame"], columns="variant", values=region))
        r = np.exp(w.sub(w["full"], axis=0).groupby("product").mean())
        print(f"\n{region}: error without the component / error of the full method\n{r.round(3).to_string()}")


if __name__ == "__main__":
    main()
