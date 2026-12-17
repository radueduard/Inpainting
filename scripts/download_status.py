"""Live progress bar for scripts/download_pmi_like.py (run it in a second terminal).

It only looks at the files on disk, so it can be started and stopped at any time.

Example:
    python scripts/download_status.py
"""

import argparse
import shutil
import time
from pathlib import Path

SERIES = {"hmi.Ic_720s": ["icnt"], "hmi.M_720s": ["blos"], "hmi.V_720s": ["vlos"],
          "hmi.B_720s": ["bmag", "binc", "bazi"]}          # in download order


def scan(out: Path):
    """{series: (complete files, bytes on disk)}, counting sorted and still unsorted files."""
    res = {}
    for series, products in SERIES.items():
        n = size = 0
        for d in [out / p for p in products] + [out / "_tmp" / series]:
            for f in d.glob("*") if d.is_dir() else ():
                try:
                    size += f.stat().st_size
                except FileNotFoundError:                  # moved while we were looking
                    continue
                n += f.suffix == ".fits"
        res[series] = (n, size)
    return res


def bar(n, total, width):
    k = min(width * n // total, width)
    return "#" * k + "-" * (width - k)


def clock(s):
    return f"{int(s) // 3600}:{int(s) // 60 % 60:02d}:{int(s) % 60:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/pmi_like")
    ap.add_argument("--n", type=int, default=30, help="number of time steps")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between updates")
    ap.add_argument("--once", action="store_true", help="print the state once and exit")
    args = ap.parse_args()

    out, total = Path(args.out), 6 * args.n
    t0, first, lines = time.time(), None, 0
    while True:
        state = scan(out)
        n, size = (sum(v[i] for v in state.values()) for i in (0, 1))
        first = first or (n, size)
        dt = time.time() - t0
        rate = (size - first[1]) / dt if dt > 0 else 0.0
        eta = clock((total - n) * dt / (n - first[0])) if n > first[0] else "--"
        width = max(min(shutil.get_terminal_size().columns - 34, 50), 10)
        text = [f"{s:12s} [{bar(k, args.n * len(SERIES[s]), width)}] {k:3d}/{args.n * len(SERIES[s])}"
                for s, (k, _) in state.items()]
        text += [f"{'total':12s} [{bar(n, total, width)}] {n:3d}/{total} {n / total:4.0%}",
                 f"{size / 1e9:.2f} GB, {rate / 1e6:.1f} MB/s, watching {clock(dt)}, ETA {eta}"
                 + ("   (waiting for JSOC to prepare the export)" if n == 0 else "")]
        if lines:
            print(f"\x1b[{lines}A", end="")
        print("\n".join("\x1b[2K" + t if lines else t for t in text), flush=True)
        lines = len(text)
        if args.once or n >= total:
            break
        time.sleep(args.interval)
    if n >= total:
        print("all files are here")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
