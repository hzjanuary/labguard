"""Unadjusted point metrics and one-to-one overlap-based event metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import binary_labels


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    marks = np.diff(np.pad(np.asarray(mask, dtype=np.int8), 1))
    return list(
        zip(
            np.flatnonzero(marks == 1).tolist(),
            np.flatnonzero(marks == -1).tolist(),
            strict=True,
        )
    )


def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y, s = binary_labels(labels), np.asarray(scores, dtype=float)
    if (
        y.ndim != 1
        or y.shape != s.shape
        or not y.size
        or not np.isfinite(s).all()
        or not np.isfinite(threshold)
    ):
        raise ValueError("Metrics require equal, finite, non-empty 1-D arrays.")
    pred = s > threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    actual, alerts = runs(y), runs(pred)
    false_runs = runs(pred & ~y)
    false_lengths = [end - start for start, end in false_runs]
    i = j = 0
    delay = []
    while i < len(actual) and j < len(alerts):
        truth_start, truth_end = actual[i]
        alert_start, alert_end = alerts[j]
        if truth_end <= alert_start:
            i += 1
        elif alert_end <= truth_start:
            j += 1
        else:
            delay.append(max(truth_start, alert_start) - truth_start)
            i += 1
            j += 1
    hit = len(delay)
    both = bool(y.any() and (~y).any())
    return {
        "point_precision": ratio(tp, tp + fp),
        "point_recall": ratio(tp, tp + fn),
        "point_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "point_average_precision": float(average_precision_score(y, s))
        if both
        else None,
        "point_roc_auc": float(roc_auc_score(y, s)) if both else None,
        "point_false_alarm_rate": ratio(fp, fp + tn),
        "false_alarms_per_1000_normal_points": 1000 * fp / (fp + tn)
        if fp + tn
        else None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "event_recall": ratio(hit, len(actual)),
        "event_precision": ratio(hit, len(alerts)),
        "event_f1": ratio(2 * hit, len(actual) + len(alerts)),
        "detected_events": hit,
        "true_events": len(actual),
        "alert_events": len(alerts),
        "false_alarm_events": len(alerts) - hit,
        # Even a matched alert can span many normal samples. Measure those
        # contiguous segments separately from unmatched predicted events.
        "false_positive_segments": len(false_runs),
        "longest_false_positive_segment_samples": max(false_lengths, default=0),
        "alert_occupancy": ratio(tp + fp, len(y)),
        "median_detection_delay_samples": float(np.median(delay)) if delay else None,
        "detection_delays_samples": delay,
    }
