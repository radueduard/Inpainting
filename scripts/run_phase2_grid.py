"""Run the phase-2 grid: loss rates x segment sizes x loss correlation x channel seeds.

One CSV per scenario in results/, named <name>_l<loss>_s<segment>_<ind|cor>_seed<k>.
Finished scenarios are skipped, so an interrupted grid can be restarted. The
core methods run everywhere; HaLRTC and the plug-and-play prior only in the 1 %
scenario with the first 2 seeds (--slow-seeds), as they are much slower.

Example:
    python scripts/run_phase2_grid.py --name p2dev --workers 8
"""

import argparse
import itertools
from pathlib import Path

from run_infill_eval import CORE, PRESETS, parser, run_evaluation


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/raw/pmi_like_1as")
    ap.add_argument("--loss", type=float, nargs="+", default=[0.005, 0.01, 0.03])
    ap.add_argument("--segment-blocks", type=int, nargs="+", default=[256, 64])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--slow-seeds", type=int, default=2)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--packet-len", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sim-workers", type=int, default=2, help="workers for the simulation, about 5 GB each")
    ap.add_argument("--keep-trials", action="store_true", help="keep the simulated trials (hundreds of GB)")
    args = ap.parse_args()

    main_segment = args.segment_blocks[0]
    for loss, seg, cor, seed in itertools.product(args.loss, args.segment_blocks, (False, True), range(args.seeds)):
        name = f"{args.name}_l{loss:g}_s{seg}_{'cor' if cor else 'ind'}_seed{seed}"
        if Path("results", f"{name}.csv").exists():
            print("skip", name)
            continue
        slow = loss == 0.01 and seg == main_segment and not cor and seed < args.slow_seeds
        a = vars(parser().parse_args(["--name", name]))
        # seeds 1000 apart: run_infill_eval adds a small per-product offset
        a |= {"data": args.data, "loss": loss, "segment_blocks": seg, "correlated_loss": cor, "seed": 1000 * seed,
              "frames": args.frames, "packet_len": args.packet_len, "workers": args.workers, "sim_workers": args.sim_workers, "mask": "all",
              "methods": PRESETS["all"] if slow else CORE, "discard_trials": not args.keep_trials}
        print("run ", name, flush=True)
        run_evaluation(a)


if __name__ == "__main__":
    main()
