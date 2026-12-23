"""Explicit local Linux collection; no networking, identifiers, or background service."""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path


def _cpu() -> tuple[int, int]:
    with Path("/proc/stat").open() as f:
        ticks = [int(v) for v in f.readline().split()[1:9]]
    return sum(ticks), ticks[3] + ticks[4]


def _memory() -> float:
    with Path("/proc/meminfo").open() as f:
        stats = {row.split(":")[0]: int(row.split()[1]) for row in f}
    return 100 * (stats["MemTotal"] - stats["MemAvailable"]) / stats["MemTotal"]


def collect(
    path: Path, n: int, interval: float, zone: int | None, authorized: bool
) -> None:
    if (
        not authorized
        or not 2 <= n <= 600
        or not 1 <= interval <= 60
        or n * interval > 3600
    ):
        raise ValueError(
            "Explicit opt-in and a bounded duration of at most one hour are required."
        )
    if zone is not None and not 0 <= zone <= 100:
        raise ValueError("Thermal zone must be between 0 and 100.")
    thermal = (
        None if zone is None else Path(f"/sys/class/thermal/thermal_zone{zone}/temp")
    )
    if thermal is not None:
        int(
            thermal.read_text()
        )  # Fail before creating the output if the chosen sensor is unavailable.
    before = _cpu()
    start = time.monotonic()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(("elapsed_seconds", "cpu_percent", "ram_percent", "temp_c"))
        for _ in range(n):
            time.sleep(interval)
            current = _cpu()
            total, idle = current[0] - before[0], current[1] - before[1]
            cpu = round(100 * (total - idle) / total, 3) if total > 0 else ""
            temp = int(thermal.read_text()) / 1000 if thermal is not None else ""
            rows.writerow(
                (round(time.monotonic() - start, 3), cpu, round(_memory(), 3), temp)
            )
            f.flush()
            before = current
