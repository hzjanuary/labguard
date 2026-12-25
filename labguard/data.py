"""Deterministic synthetic telemetry and strict local TSB-AD CSV ingestion."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def binary_labels(labels: np.ndarray) -> np.ndarray:
    """Reject invalid labels before coercing them into boolean masks."""
    y = np.asarray(labels)
    if (
        y.ndim != 1
        or not y.size
        or y.dtype.kind not in "biuf"
        or not np.isin(y, (0, 1)).all()
    ):
        raise ValueError("Expected non-empty, one-dimensional binary labels.")
    return y.astype(bool)


@dataclass(frozen=True)
class Series:
    values: np.ndarray
    labels: np.ndarray
    train_end: int
    name: str
    columns: tuple[str, ...]
    sample_interval_seconds: int | None = None


def synthetic(seed: int, size: int = 2048) -> Series:
    if size < 1024:
        raise ValueError("Synthetic series needs at least 1024 samples.")
    rng = np.random.default_rng(seed)
    t = np.arange(size)
    jobs = np.zeros(size)
    for i in rng.integers(16, size - 35, size // 44):
        jobs[i : i + 24] += rng.uniform(4, 12)
    cpu = 38 + 11 * np.sin(t / 30) + 4 * np.sin(t / 7) + jobs + rng.normal(0, 2.3, size)
    ram = 49 + 4 * np.sin(t / 123) + 0.21 * jobs + rng.normal(0, 0.7, size)
    temp = np.empty(size)
    temp[0] = 50
    for i in range(1, size):
        temp[i] = 0.90 * temp[i - 1] + 0.10 * (37 + 0.30 * cpu[i]) + rng.normal(0, 0.35)
    labels = np.zeros(size, dtype=np.int8)
    train_end = size // 2
    # Non-overlapping events, strictly after the fit/calibration prefix.
    # Five types plus intensity/timing jitter are fixed in advance, not by results.
    for j, event in enumerate(("cpu", "ram", "thermal", "compound", "pulse")):
        start = train_end + int((size - train_end) * (0.10 + 0.17 * j))
        start += int(rng.integers(-12, 13))
        width = (15, 36, 28, 27, 3)[j]
        sl = slice(start, start + width)
        gain = rng.uniform(0.85, 1.15)
        if event in {"cpu", "compound", "pulse"}:
            cpu[sl] += gain * (36 if event != "compound" else 19)
        if event in {"ram", "compound"}:
            ram[sl] += gain * np.linspace(4, 29 if event == "ram" else 12, width)
        if event in {"thermal", "compound"}:
            temp[sl] += gain * (11 if event == "thermal" else 6)
        labels[sl] = 1
    values = np.column_stack((np.clip(cpu, 0, 100), np.clip(ram, 0, 100), temp))
    return Series(
        values,
        labels,
        train_end,
        f"synthetic-{seed}",
        ("cpu_percent", "ram_percent", "temp_c"),
        60,
    )


def load_tsb(path: Path) -> Series:
    marker = re.search(r"_tr_(\d+)_1st_(\d+)\.csv$", path.name)
    if marker is None:
        raise ValueError(
            "Keep the official TSB-AD filename; it encodes the train cutoff."
        )
    cutoff, first = map(int, marker.groups())
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("TSB-AD CSV exceeds the 64 MiB local input limit.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        if (
            headers.count("Label") != 1
            or len(set(headers)) != len(headers)
            or len(headers) < 2
        ):
            raise ValueError(
                "Expected one Label field and unique numeric feature columns."
            )
        label_idx = headers.index("Label")
        cols = tuple(h for i, h in enumerate(headers) if i != label_idx)
        values, labels = [], []
        for row in reader:
            if len(row) != len(headers):
                raise ValueError(
                    "Ragged rows are not accepted; preserve upstream row indices."
                )
            label = float(row[label_idx])
            if label not in (0, 1):
                raise ValueError("TSB-AD labels must be binary.")
            labels.append(int(label))
            values.append([float(x) for i, x in enumerate(row) if i != label_idx])
    x, y = np.asarray(values, dtype=float), np.asarray(labels, dtype=np.int8)
    if not (32 <= cutoff < len(y) and x.ndim == 2 and np.isfinite(x).all()):
        raise ValueError("Invalid cutoff, rows, or non-finite feature value.")
    anomaly_rows = np.flatnonzero(y)
    # Upstream encodes the first anomaly as an index; allow the common 0/1-based
    # display convention for that metadata, but always use the direct train slice.
    if len(anomaly_rows) == 0 or abs(int(anomaly_rows[0]) - first) > 1:
        raise ValueError("First anomaly metadata does not match labels.")
    return Series(x, y, cutoff, path.stem, cols)


@dataclass(frozen=True)
class Partitions:
    fit: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    labels: np.ndarray
    test_indices: np.ndarray
    fit_end: int
    train_end: int
    mean: np.ndarray
    scale: np.ndarray


def partition(series: Series, window: int) -> Partitions:
    if not 4 <= window <= 128:
        raise ValueError("Window must be between 4 and 128.")
    cutoff = series.train_end
    fit_end = 3 * cutoff // 4
    values = np.asarray(series.values, dtype=float)
    y = binary_labels(series.labels)
    if (
        values.ndim != 2
        or values.shape[1] == 0
        or len(values) != len(y)
        or len(series.columns) != values.shape[1]
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected aligned, finite feature rows and labels.")
    if min(fit_end, cutoff - fit_end, len(y) - cutoff) < window + 4:
        raise ValueError(
            "Each chronological partition requires at least window+4 rows."
        )
    if y[:cutoff].any():
        raise ValueError(
            "Marked anomalies in the declared clean training prefix; no rows were silently filtered."
        )
    mean = values[:fit_end].mean(axis=0)
    scale = values[:fit_end].std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (values - mean) / scale

    def windows(part: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(
            np.lib.stride_tricks.sliding_window_view(part, window, axis=0).swapaxes(
                1, 2
            )
        )

    indices = np.arange(cutoff + window - 1, len(y))
    return Partitions(
        windows(z[:fit_end]),
        windows(z[fit_end:cutoff]),
        windows(z[cutoff:]),
        y[indices],
        indices,
        fit_end,
        cutoff,
        mean,
        scale,
    )
