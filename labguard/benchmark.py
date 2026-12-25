"""Reproducible evaluation with held-out labels used only for measuring outcomes."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import sklearn

from .data import Series, partition
from .metrics import evaluate
from .models import detectors


def evaluate_series(
    series: Series, window: int, rate: float, seed: int, epochs: int,
    *, extra_models: dict | None = None,
) -> tuple[dict, dict]:
    if not 0.001 <= rate <= 0.20 or not 1 <= epochs <= 60:
        raise ValueError(
            "Calibration tail rate or epoch limit is outside the supported range."
        )
    p = partition(series, window)
    results = {}
    signals = {}
    models = detectors(seed, epochs)
    if extra_models:
        if models.keys() & extra_models.keys():
            raise ValueError("Additional detectors cannot replace existing baselines.")
        models.update(extra_models)
    for name, model in models.items():
        t = perf_counter_ns()
        model.fit(p.fit)
        fit_seconds = (perf_counter_ns() - t) / 1e9
        calibration = model.score(p.calibration)
        threshold = float(np.quantile(calibration, 1 - rate, method="higher"))
        scores = model.score(p.test)
        for _ in range(3):
            model.score(p.test[:1])
        timing = []
        for i in np.linspace(0, len(p.test) - 1, 30, dtype=int):
            t = perf_counter_ns()
            model.score(p.test[i : i + 1])
            timing.append((perf_counter_ns() - t) / 1000)
        measured = evaluate(p.labels, scores, threshold)
        interval = series.sample_interval_seconds
        delay = measured["median_detection_delay_samples"]
        results[name] = {
            **measured,
            "false_alert_events_per_scored_hour": (
                measured["false_alarm_events"] * 3600 / (len(p.test) * interval)
                if interval
                else None
            ),
            "median_detection_delay_seconds": delay * interval
            if interval and delay is not None
            else None,
            "threshold": threshold,
            "calibration_observed_rate": float(np.mean(calibration > threshold)),
            "fit_seconds": fit_seconds,
            "score_p50_us": float(np.quantile(timing, 0.50)),
            "score_p95_us": float(np.quantile(timing, 0.95)),
            "timed_single_windows": len(timing),
        }
        signals[name] = (scores, threshold)
    return {
        "series": series.name,
        "samples": len(series.labels),
        "features": len(series.columns),
        "fit_end": p.fit_end,
        "train_end": p.train_end,
        "fit_windows": len(p.fit),
        "calibration_windows": len(p.calibration),
        "test_windows": len(p.test),
        "first_scored_test_index": int(p.test_indices[0]),
        "sample_interval_seconds": series.sample_interval_seconds,
        "unscored_test_prefix": window - 1,
        "excluded_anomalous_test_prefix_points": int(
            series.labels[p.train_end : p.test_indices[0]].sum()
        ),
        "models": results,
    }, {"indices": p.test_indices, "labels": p.labels, "signals": signals}


def report(
    rows: list[dict],
    group: str,
    window: int,
    rate: float,
    epochs: int,
    seeds: list[int],
) -> dict:
    metrics = (
        "point_average_precision",
        "point_f1",
        "event_recall",
        "event_f1",
        "false_alarms_per_1000_normal_points",
        "false_positive_segments",
        "longest_false_positive_segment_samples",
        "alert_occupancy",
        "false_alert_events_per_scored_hour",
        "median_detection_delay_samples",
        "median_detection_delay_seconds",
        "score_p95_us",
    )
    aggregate = {}
    for name in rows[0]["models"]:
        aggregate[name] = {}
        for metric in metrics:
            values = [
                r["models"][name][metric]
                for r in rows
                if r["models"][name][metric] is not None
            ]
            aggregate[name][metric] = {
                "mean": float(np.mean(values)) if values else None,
                "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "series_count": len(values),
            }
    return {
        "protocol": "LabGuard 0.1 chronological holdout (not the official TSB-AD leaderboard protocol)",
        "group": group,
        "window": window,
        "calibration_tail": rate,
        "epochs": epochs,
        "seeds": seeds,
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.system(),
            "machine": platform.machine(),
        },
        "per_series": rows,
        "macro_by_series": aggregate,
    }


def save_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
