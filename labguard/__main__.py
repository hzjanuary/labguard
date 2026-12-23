"""LabGuard command-line entry point. No command automatically uses a network."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from threadpoolctl import threadpool_limits

from .benchmark import evaluate_series, report, save_report
from .data import load_tsb, synthetic
from .telemetry import collect


def main() -> int:
    p = argparse.ArgumentParser(prog="labguard")
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser(
        "synthetic", help="run a deterministic local synthetic benchmark"
    )
    s.add_argument("--seeds", nargs="+", default=[7, 19, 43], type=int)
    s.add_argument("--size", type=int, default=2048)
    s.add_argument("--plot", type=Path, help="write a synthetic test plot as SVG")
    t = sub.add_parser("tsb", help="evaluate a locally supplied official TSB-AD CSV")
    t.add_argument("csv", type=Path)
    t.add_argument("--seed", type=int, default=7)
    for command in (s, t):
        command.add_argument("--window", type=int, default=16)
        command.add_argument("--epochs", type=int, default=8)
        command.add_argument("--expected-clean-tail", type=float, default=0.01)
        command.add_argument("--output", type=Path, required=True)
    collect_cmd = sub.add_parser(
        "collect", help="explicit, local-only Linux telemetry capture"
    )
    collect_cmd.add_argument("--confirm-local", action="store_true", required=True)
    collect_cmd.add_argument("--output", type=Path, required=True)
    collect_cmd.add_argument("--samples", type=int, default=60)
    collect_cmd.add_argument("--interval", type=float, default=2)
    collect_cmd.add_argument("--thermal-zone", type=int)
    args = p.parse_args()
    try:
        if args.action == "collect":
            collect(
                args.output,
                args.samples,
                args.interval,
                args.thermal_zone,
                args.confirm_local,
            )
            print("Saved private local telemetry. It was not uploaded.")
            return 0
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.action == "synthetic":
            if not 1 <= len(args.seeds) <= 20 or not 1024 <= args.size <= 32768:
                raise ValueError(
                    "Use 1–20 seeds and 1024–32768 generated samples per seed."
                )
            if len(set(args.seeds)) != len(args.seeds):
                raise ValueError("Synthetic seeds must be distinct.")
            if args.plot and (
                args.plot.suffix != ".svg"
                or args.plot.exists()
                or args.plot.resolve() == args.output.resolve()
            ):
                raise ValueError("Choose a separate new .svg output path for the plot.")
            seeds = args.seeds
            series = [synthetic(seed, args.size) for seed in seeds]
        else:
            seeds, series = [args.seed], [load_tsb(args.csv)]
        if not all(0 <= seed < 2**32 for seed in seeds):
            raise ValueError("Seeds must be unsigned 32-bit integers.")
        runs = []
        with threadpool_limits(limits=1):
            for i, (item, seed) in enumerate(zip(series, seeds, strict=True)):
                row, trace = evaluate_series(
                    item, args.window, args.expected_clean_tail, seed, args.epochs
                )
                runs.append(row)
                if i == 0 and args.action == "synthetic" and args.plot:
                    from .plot import synthetic_figure

                    synthetic_figure(args.plot, item, trace, seed)
        payload = report(
            runs, args.action, args.window, args.expected_clean_tail, args.epochs, seeds
        )
        if args.action == "tsb":
            with args.csv.open("rb") as source:
                payload["source_csv_sha256"] = hashlib.file_digest(
                    source, "sha256"
                ).hexdigest()
        save_report(args.output, payload)
        print("Saved benchmark report.")
        return 0
    except (ValueError, OSError) as exc:
        print(f"LabGuard: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
