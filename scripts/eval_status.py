"""Live progress bars for scripts/run_infill_eval.py (run it in a second terminal).

It only reads files, so it can be started and stopped at any time. Without
--name it follows the most recent run. A run started before progress files
existed needs its console output (--log).

Example:
    python scripts/eval_status.py --name p2_test
"""

import argparse
import json
import re
import time
from pathlib import Path

from download_status import bar, clock


def read_json(f):
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):                    # absent, or being written right now
        return None


def newest_run():
    runs = [d for d in Path("trials").iterdir() if d.is_dir()]
    if not runs:
        raise SystemExit("no run in trials/")
    return max(runs, key=lambda d: d.stat().st_mtime).name


class Run:
    def __init__(self, name, log, frames):
        self.dir, self.csv = Path("trials", name), Path("results", f"{name}.csv")
        self.log, self.frames, self.damaged = log, frames, {}

    def state(self):
        """(simulated, frames to simulate, evaluated, jobs or None, start of the evaluation or None)"""
        p = read_json(self.dir / "progress.json")
        since = p["started"] if p else 0
        metas = [f for f in self.dir.glob("*/frame_*/meta.json") if f.stat().st_mtime >= since]
        if p:
            return len(metas), p["frames"], len(list((self.dir / "_done").glob("*"))), p["jobs"], p.get("eval")
        done = 0
        if self.log:
            done = len(re.findall(r"frame \d+: done", self.log.read_text(errors="replace")))
        jobs = start = None
        if len(metas) >= self.frames:                # phase-1 rule: frames with lost blocks
            for f in metas:
                if f not in self.damaged and (m := read_json(f)):
                    self.damaged[f] = m["blocks_lost"] > 0
            jobs, start = sum(self.damaged.values()), max(f.stat().st_mtime for f in metas)
        return len(metas), self.frames, done, jobs, start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="run name (default: the most recent one)")
    ap.add_argument("--log", type=Path, help="console output of the run, if it has no progress files")
    ap.add_argument("--frames", type=int, default=180, help="frames of all products (only used with --log)")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--once", action="store_true", help="print the state once and exit")
    args = ap.parse_args()
    name = args.name or newest_run()
    run, lines = Run(name, args.log, args.frames), 0
    while True:
        sim, frames, done, jobs, start = run.state()
        csv = run.csv.exists() and (jobs is None or done >= jobs)
        finished = csv and (not run.dir.exists() or run.csv.stat().st_mtime >= (start or 0))
        text = [f"run {name}", f"{'simulate':10s} [{bar(sim, frames, 46)}] {sim:4d}/{frames}"]
        if jobs is None:
            text += [f"{'evaluate':10s} [{bar(0, 1, 46)}]  waiting for the simulation",
                     "frames are saved one product at a time, so the first bar moves in jumps"]
        else:
            spent = time.time() - start
            eta = clock(spent / done * (jobs - done)) if done else "--"
            text += [f"{'evaluate':10s} [{bar(done, max(jobs, 1), 46)}] {done:4d}/{jobs} {done / max(jobs, 1):4.0%}",
                     "writing the results" if done >= jobs else f"evaluating for {clock(spent)}, ETA {eta}"]
        if finished:
            text[-1] = f"finished: {run.csv}"
        if lines:
            print(f"\x1b[{lines}A", end="")
        print("\n".join("\x1b[2K" + t if lines else t for t in text), flush=True)
        lines = len(text)
        if finished or args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
