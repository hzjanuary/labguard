"""Frozen, locally supplied NAB real-series holdout; no network or raw-row output."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import evaluate_series, report, save_report
from .data import Series
from .models import RollingMAD

WINDOW = 16
CALIBRATION_TAIL = 0.01
SEED = 7
EPOCHS = 8
NAB_COMMIT = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
# Bind the manifest contents to the published cohort, not just its path names.
MANIFEST_SHA256 = "ba7c87b6c240b53efc3b89acacdb125b1bf13b7f05735b093f03acfef852983e"
# Freeze selection by domain/metric before evaluating any detectors. The candidate
# uses no empirical tuning on these traces. Exclude the old TSB-NAB pilot.
PATHS = (
    "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_53ea38.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
    "realAWSCloudwatch/ec2_disk_write_bytes_1ef3de.csv",
    "realAWSCloudwatch/ec2_network_in_257a54.csv",
    "realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv",
    "realKnownCause/ambient_temperature_system_failure.csv",
    "realKnownCause/cpu_utilization_asg_misconfiguration.csv",
    "realKnownCause/ec2_request_latency_system_failure.csv",
    "realKnownCause/machine_temperature_system_failure.csv",
)
# This exact prefix identifies the previously reported TSB-AD NAB pilot even
# when downstream labels/row counts differ. No raw prior rows are distributed:
# verify by a SHA256 digest of normalized first ten numeric observations.
# The digest is calculated from the fixed metadata source before evaluation.
PRIOR_PREFIX_DIGEST = "3416d4663af9a27cb2ae3c1e012ff30354d007e8f41ad746dea055e8b7a1e93d"


class LocalGlobalMAD:
    """Max of the existing causal MAD and a frozen fit-only level deviation.

    Local deviations respond to abrupt changes; a fit-only robust location
    can retain evidence after the local window adapts to a persistent shift.
    Both scales retain the rolling baseline's fixed standardized floor.
    """

    def fit(self, x: np.ndarray) -> None:
        fit_rows = np.concatenate((x[0, :-1], x[:, -1]), axis=0)
        self.location = np.median(fit_rows, axis=0)
        self.scale = np.maximum(
            1.4826 * np.median(np.abs(fit_rows - self.location), axis=0), 0.15
        )

    def score(self, x: np.ndarray) -> np.ndarray:
        global_score = np.max(
            np.abs(x[:, -1] - self.location) / self.scale, axis=1
        )
        return np.maximum(RollingMAD().score(x), global_score)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefix_digest(values: np.ndarray) -> str:
    return hashlib.sha256(
        ",".join(format(float(v), ".10g") for v in values[:10]).encode("ascii")
    ).hexdigest()


def contains_prior_signature(values: np.ndarray) -> bool:
    return any(
        prefix_digest(values[i : i + 10]) == PRIOR_PREFIX_DIGEST
        for i in range(len(values) - 9)
    )


def read_series(path: Path, key: str, windows: dict) -> tuple[Series, str | None]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["timestamp", "value"]:
            raise ValueError(f"Unexpected NAB columns: {key}")
        rows = [(datetime.fromisoformat(r["timestamp"]), float(r["value"])) for r in reader]
    timestamps, values = zip(*rows, strict=True)
    x = np.asarray(values, dtype=float)
    invalid_rows = not np.isfinite(x).all() or any(
        first >= second for first, second in zip(timestamps, timestamps[1:])
    )
    labels = np.zeros(len(x), dtype=np.int8)
    for raw_start, raw_end in windows[key]:
        start, end = datetime.fromisoformat(raw_start), datetime.fromisoformat(raw_end)
        if start > end:
            raise ValueError(f"Invalid annotation window: {key}")
        labels |= np.asarray([start <= t <= end for t in timestamps], dtype=np.int8)
    cutoff = len(x) // 4
    # Explicitly exclude invalid/duplicate chronology; never sort or repair rows.
    # Eligibility is based on source quality and annotation metadata, not scores.
    reason = None
    if invalid_rows:
        reason = "nonfinite_or_nonmonotonic_timestamp"
    elif contains_prior_signature(x):
        reason = "previous_tsb_nab_pilot_signature"
    elif labels[:cutoff].any():
        reason = "annotated_event_in_first_25_percent"
    elif min(3 * cutoff // 4, cutoff - 3 * cutoff // 4, len(x) - cutoff) < WINDOW + 4:
        reason = "insufficient_chronological_windows"
    elif not labels[cutoff + WINDOW - 1 :].any():
        reason = "no_scored_anomaly_window"
    return Series(x[:, None], labels, cutoff, key, ("value",)), reason


def run(nab_dir: Path, manifest: dict) -> dict:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected frozen holdout manifest.")
    label_path = nab_dir / "labels" / "combined_windows.json"
    if digest(label_path) != manifest["labels_sha256"]:
        raise ValueError("NAB annotation checksum mismatch.")
    windows = json.loads(label_path.read_text(encoding="utf-8"))
    rows, excluded, eligible = [], [], []
    # Check all pinned sources and freeze eligibility before model scoring.
    for key in PATHS:
        expected = manifest["series"][key]
        path = nab_dir / "data" / key
        if digest(path) != expected:
            raise ValueError(f"NAB source checksum mismatch: {key}")
        series, reason = read_series(path, key, windows)
        if reason:
            excluded.append({"series": key, "reason": reason, "samples": len(series.labels)})
        else:
            eligible.append(series)
    with threadpool_limits(limits=1):
        for series in eligible:
            print(f"Evaluating {series.name}", flush=True)
            row, _ = evaluate_series(
                series, WINDOW, CALIBRATION_TAIL, SEED, EPOCHS,
                extra_models={"local_global_mad": LocalGlobalMAD()},
            )
            rows.append(row)
    if not rows:
        raise ValueError("No eligible frozen holdout series.")
    result = report(rows, "NAB real telemetry / annotated anomaly windows", WINDOW,
                    CALIBRATION_TAIL, EPOCHS, [SEED])
    result["protocol"] = "LabGuard NAB real-series holdout: first 25% fit/calibration, 75% untouched scoring; not official NAB scores"
    result["source_manifest"] = manifest
    result["excluded_series"] = excluded
    result["candidate"] = "Max of causal rolling MAD and fit-only global median/MAD; no held-out tuning."
    for group in sorted({r["series"].split("/")[0] for r in rows}):
        group_rows = [r for r in rows if r["series"].startswith(group + "/")]
        result.setdefault("macro_by_source_group", {})[group] = report(
            group_rows, group, WINDOW, CALIBRATION_TAIL, EPOCHS, [SEED]
        )["macro_by_series"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nab-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("results/nab-holdout-manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    save_report(args.output, run(args.nab_dir, manifest))
    print(f"Saved holdout benchmark: {args.output}")


if __name__ == "__main__":
    main()
