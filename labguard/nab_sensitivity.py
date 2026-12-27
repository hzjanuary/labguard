"""Read-only, post-hoc sensitivity analysis of archived paired NAB counters."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

MODELS = ("rolling_mad", "local_global_mad")


def _count(metrics: dict, key: str) -> int:
    value = metrics[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected a nonnegative integer: {key}")
    return value


def _metrics(metrics: dict) -> dict:
    values = {
        key: _count(metrics, key)
        for key in ("fp", "tn", "false_alarm_events", "detected_events", "true_events")
    }
    values["normal_points"] = values["fp"] + values["tn"]
    f1 = metrics["event_f1"]
    if (
        type(f1) not in (int, float)
        or not math.isfinite(f1)
        or not 0 <= f1 <= 1
        or not values["normal_points"]
        or not 0 < values["true_events"]
        or values["detected_events"] > values["true_events"]
    ):
        raise ValueError("Invalid paired event metrics or denominators.")
    # Use archived counts to calculate the point rate, never invert macro means.
    values["event_f1"] = f1
    values["false_points_per_1000_normal"] = (
        1000 * values["fp"] / values["normal_points"]
    )
    return values


def _aggregate(rows: list[dict]) -> dict:
    return {
        model: {
            "macro_event_f1": mean(row[model]["event_f1"] for row in rows),
            "macro_false_points_per_1000_normal": mean(
                row[model]["false_points_per_1000_normal"] for row in rows
            ),
            **{
                key: sum(row[model][key] for row in rows)
                for key in (
                    "normal_points", "fp", "false_alarm_events",
                    "detected_events", "true_events",
                )
            },
        }
        for model in MODELS
    }


def summarize(report: dict) -> dict:
    """Pair identical series and retain a full-set total plus every omission."""
    rows = []
    names = set()
    for row in report["per_series"]:
        name = row["series"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Expected unique, nonempty series identifiers.")
        names.add(name)
        paired = {model: _metrics(row["models"][model]) for model in MODELS}
        a, b = (paired[model] for model in MODELS)
        if any(a[key] != b[key] for key in ("normal_points", "true_events")):
            raise ValueError(f"Unmatched paired denominators: {name}")
        rows.append({"series": name, **paired})
    if len(rows) < 2:
        raise ValueError("At least two paired series are needed.")
    rows.sort(key=lambda row: row["series"])
    return {
        "all_series": _aggregate(rows),
        "per_series": rows,
        "leave_one_out": [
            {
                "omitted": row["series"],
                "summary": _aggregate([other for other in rows if other is not row]),
            }
            for row in rows
        ],
    }


def render(report: dict, digest: str) -> str:
    result = summarize(report)
    all_series = result["all_series"]
    a, b = (all_series[model] for model in MODELS)
    lines = [
        "# NAB paired sensitivity diagnostic",
        "",
        f"Post-hoc read-only analysis of the archived {len(result['per_series'])}-series result. The",
        "all-series macro metrics remain primary; the omitted-series folds are",
        "influence diagnostics, not threshold tuning, exclusion criteria or new runs.",
        "",
        f"Input SHA-256: \x60{digest}\x60",
        "",
        "Rolling MAD → local + global MAD:",
        "",
        f"- Pooled detected windows: {a['detected_events']}/{a['true_events']} → "
        f"{b['detected_events']}/{b['true_events']}.",
        f"- Pooled false-positive points: {a['fp']:,} → {b['fp']:,} "
        f"(same {a['normal_points']:,} normal points).",
        f"- Pooled unmatched alert episodes: {a['false_alarm_events']:,} → "
        f"{b['false_alarm_events']:,}.",
        "",
        "## Paired series burden",
        "",
        "| Series | Detected / true | False-positive points | Unmatched alert episodes |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in result["per_series"]:
        a, b = (row[model] for model in MODELS)
        lines.append(
            f"| \x60{row['series']}\x60 | {a['detected_events']}/{a['true_events']} → "
            f"{b['detected_events']}/{b['true_events']} | {a['fp']} → {b['fp']} | "
            f"{a['false_alarm_events']} → {b['false_alarm_events']} |"
        )
    lines += [
        "",
        "## Leave-one-series-out",
        "",
        "| Omitted series | Detection (rolling → hybrid) | Macro event F1 (rolling → hybrid) | Δ F1 | Macro false points / 1k normal (rolling → hybrid) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    entries = [("None (primary)", all_series)] + [
        (f"\x60{fold['omitted']}\x60", fold["summary"])
        for fold in result["leave_one_out"]
    ]
    for name, entry in entries:
        a, b = (entry[model] for model in MODELS)
        lines.append(
            f"| {name} | {a['detected_events']}/{a['true_events']} → "
            f"{b['detected_events']}/{b['true_events']} | "
            f"{a['macro_event_f1']:.5f} → {b['macro_event_f1']:.5f} | "
            f"{b['macro_event_f1'] - a['macro_event_f1']:+.5f} | "
            f"{a['macro_false_points_per_1000_normal']:.5f} → "
            f"{b['macro_false_points_per_1000_normal']:.5f} |"
        )
    lines += [
        "",
        "False-positive points and unmatched alert episodes are distinct: a matched",
        "alert can include normal points, and separate runs within one annotation",
        "window can be unmatched. These archived counters do not identify human",
        "notifications, alert durations or rates per hour. No claim of statistical",
        "significance, physical fault onset or production performance is made.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Archived paired NAB JSON")
    args = parser.parse_args()
    raw = args.report.read_bytes()
    print(render(json.loads(raw), hashlib.sha256(raw).hexdigest()), end="")


if __name__ == "__main__":
    main()
