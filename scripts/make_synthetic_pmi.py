"""Write a synthetic PMI-like sequence in the layout of data/raw/pmi_like_1as.

For testing the evaluation chain without JSOC data. Never use it for results.

Example:
    python scripts/make_synthetic_pmi.py --size 512 --n 8
    python scripts/run_infill_eval.py --data data/raw/synthetic_pmi --segment-blocks 64 --packet-len 272 --name synth
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits

from hmi_infill.synthetic import pmi_sequence


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/synthetic_pmi")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for products, header in pmi_sequence(args.n, args.size, args.seed):
        stamp = header["T_REC"].replace(".", "").replace(":", "").removesuffix("_TAI")
        for p, d in products.items():
            f = Path(args.out, p, f"{p}_{stamp}.fits")
            f.parent.mkdir(parents=True, exist_ok=True)
            h = header.copy()
            h["HISTORY"] = "SYNTHETIC data (hmi_infill.synthetic.pmi_sequence)"
            fits.PrimaryHDU(d.astype(np.float32), header=h).writeto(f, overwrite=True)
    print(f"wrote {args.n} time steps to {args.out}")


if __name__ == "__main__":
    main()
