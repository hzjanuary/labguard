import csv
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from labguard.data import Series, load_tsb, partition, synthetic
from labguard.metrics import evaluate, runs
from labguard.models import LSTM, RollingMAD
from labguard.telemetry import collect


class DatasetTests(unittest.TestCase):
    def test_generation_and_causal_partition(self):
        a, b = synthetic(7, 1024), synthetic(7, 1024)
        np.testing.assert_equal(a.values, b.values)
        self.assertEqual(len(runs(a.labels)), 5)
        self.assertFalse(a.labels[: a.train_end].any())
        split = partition(a, 16)
        changed = a.values.copy()
        changed[split.fit_end :] += 10
        variant = partition(
            Series(changed, a.labels, a.train_end, a.name, a.columns), 16
        )
        np.testing.assert_array_equal(split.fit, variant.fit)
        np.testing.assert_array_equal(split.mean, variant.mean)
        np.testing.assert_array_equal(split.scale, variant.scale)
        fit_only = (a.values[: split.fit_end] - split.mean) / split.scale
        np.testing.assert_allclose(split.fit[-1, -1], fit_only[-1])
        self.assertEqual(split.test_indices[0], a.train_end + 15)
        np.testing.assert_allclose(
            split.test[0, 0], (a.values[a.train_end] - split.mean) / split.scale
        )

    def test_official_csv_cutoff_and_strict_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "001_NAB_id_1_Facility_tr_48_1st_65.csv")
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("temperature", "fan", "Label"))
                writer.writerows((i, i + 0.02, int(i == 65)) for i in range(90))
            data = load_tsb(path)
            self.assertEqual(data.train_end, 48)
            self.assertEqual(data.columns, ("temperature", "fan"))
            self.assertEqual(partition(data, 4).test_indices[0], 51)
            with path.open("a") as f:
                f.write("not,a,valid\n")
            with self.assertRaises(ValueError):
                load_tsb(path)

    def test_invalid_label_and_feature_shapes_rejected_before_partition(self):
        a = synthetic(7, 1024)
        for invalid in (a.labels.reshape(-1, 1), np.full(1024, np.nan),
                        np.full(1024, 2), np.full(1024, "0")):
            with self.subTest(dtype=invalid.dtype, shape=invalid.shape):
                with self.assertRaisesRegex(ValueError, "binary labels"):
                    partition(Series(a.values, invalid, a.train_end, a.name, a.columns), 16)
        with self.assertRaisesRegex(ValueError, "aligned"):
            partition(Series(a.values[:, :0], a.labels, a.train_end, a.name, ()), 16)

    def test_train_prefix_not_silently_repaired(self):
        series = synthetic(19, 1024)
        series.labels[0] = 1
        with self.assertRaisesRegex(ValueError, "clean training"):
            partition(series, 16)


class MetricTests(unittest.TestCase):
    def test_long_alert_cannot_claim_two_truth_events(self):
        labels = np.array([0, 1, 1, 0, 0, 1, 1, 0, 0])
        score = np.array([0, 0, 1, 1, 1, 1, 1, 0, 1])
        result = evaluate(labels, score, 0.5)
        self.assertEqual(result["detected_events"], 1)
        self.assertEqual(result["event_recall"], 0.5)
        self.assertEqual(result["event_precision"], 0.5)
        self.assertEqual(result["false_alarm_events"], 1)
        self.assertEqual(result["detection_delays_samples"], [1])
        self.assertEqual(
            (result["tp"], result["fp"], result["tn"], result["fn"]), (3, 3, 2, 1)
        )

    def test_matched_alert_does_not_hide_false_positive_burden(self):
        # A single matched alert includes a normal prefix and suffix.
        labels = [0, 0, 1, 1, 0, 0, 0, 0]
        result = evaluate(labels, [1, 1, 1, 1, 1, 1, 1, 0], 0.5)
        self.assertEqual(result["false_alarm_events"], 0)
        self.assertEqual(result["false_positive_segments"], 2)
        self.assertEqual(result["longest_false_positive_segment_samples"], 3)
        self.assertEqual(result["alert_occupancy"], 7 / 8)
        clean = evaluate(labels, labels, 0.5)
        self.assertEqual(clean["false_positive_segments"], 0)
        self.assertEqual(clean["longest_false_positive_segment_samples"], 0)
        self.assertEqual(clean["alert_occupancy"], 2 / 8)

    def test_malformed_labels_do_not_become_anomalies(self):
        for labels in ([0, np.nan], [0, 2], [0, -1], ["0", "1"], [[0], [1]]):
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(ValueError, "binary labels"):
                    evaluate(labels, [0, 1], 0.5)

    def test_empty_truth_has_no_rank_metrics_and_no_faked_recall(self):
        result = evaluate(np.zeros(5), np.arange(5), 6)
        self.assertIsNone(result["point_average_precision"])
        self.assertIsNone(result["event_recall"])
        self.assertIsNone(result["median_detection_delay_samples"])


class DetectorTests(unittest.TestCase):
    def test_lstm_backprop_matches_finite_differences(self):
        rng = np.random.default_rng(3)
        model = LSTM(3, 1, hidden=3)
        model._init(2, rng)
        batch = rng.normal(size=(2, 6, 2))
        gradients = model._gradient(batch)

        def loss():
            y, _, _ = model._forward(batch[:, :-1])
            return np.mean((y - batch[:, -1]) ** 2)

        for param, grad in zip(model.params, gradients, strict=True):
            for idx in ((0,) * param.ndim, tuple(n - 1 for n in param.shape)):
                original = param[idx]
                param[idx] = original + 1e-6
                up = loss()
                param[idx] = original - 1e-6
                down = loss()
                param[idx] = original
                self.assertTrue(
                    math.isclose(
                        grad[idx], (up - down) / 2e-6, rel_tol=2e-4, abs_tol=1e-8
                    )
                )

    def test_rolling_mad_uses_only_previous_observations(self):
        model = RollingMAD()
        x = np.zeros((2, 16, 1))
        x[1, -1] = 10
        self.assertEqual(model.score(x)[0], 0)
        self.assertTrue(model.score(x)[1] > 60)


class CliTests(unittest.TestCase):
    def test_entry_point_produces_real_metrics_for_all_four_methods(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d, "report.json")
            plot = Path(d, "plot.svg")
            cmd = [
                sys.executable,
                "-m",
                "labguard",
                "synthetic",
                "--seeds",
                "7",
                "--size",
                "1024",
                "--epochs",
                "1",
                "--output",
                os.fspath(report),
                "--plot",
                os.fspath(plot),
            ]
            out = subprocess.run(
                cmd, check=True, capture_output=True, text=True, timeout=90
            )
            self.assertIn("Saved benchmark", out.stdout)
            run = json.loads(report.read_text())
            svg = ElementTree.parse(plot).getroot()
            self.assertEqual(svg.tag, "{http://www.w3.org/2000/svg}svg")
            self.assertEqual(len(svg.findall(".//{http://www.w3.org/2000/svg}polyline")), 7)
            self.assertNotIn("href=", plot.read_text())
            self.assertIn("Calibration threshold".lower(), plot.read_text().lower())
            self.assertEqual(
                set(run["macro_by_series"]),
                {
                    "isolation_forest",
                    "dense_autoencoder",
                    "lstm_forecaster",
                    "rolling_mad",
                },
            )
            for row in run["per_series"][0]["models"].values():
                self.assertEqual(row["true_events"], 5)
                self.assertTrue(0 <= row["event_recall"] <= 1)
                self.assertGreater(row["score_p95_us"], 0)
                self.assertGreaterEqual(row["false_alert_events_per_scored_hour"], 0)
                self.assertEqual(row["alert_occupancy"], (row["tp"] + row["fp"]) /
                                 (row["tp"] + row["fp"] + row["tn"] + row["fn"]))
                self.assertLessEqual(row["longest_false_positive_segment_samples"], row["fp"])
                self.assertLessEqual(row["false_positive_segments"], row["fp"])
            for summary in run["macro_by_series"].values():
                self.assertEqual(summary["alert_occupancy"]["series_count"], 1)
                self.assertEqual(summary["false_positive_segments"]["series_count"], 1)
                self.assertEqual(summary["longest_false_positive_segment_samples"]["series_count"], 1)
            retry = subprocess.run(
                cmd, check=False, capture_output=True, text=True, timeout=20
            )
            self.assertEqual(retry.returncode, 2)

    def test_collection_requires_opt_in_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "local.csv")
            with self.assertRaises(ValueError):
                collect(path, 2, 1, None, False)
            self.assertFalse(path.exists())
            with (
                patch(
                    "labguard.telemetry._cpu", side_effect=[(10, 6), (30, 9), (50, 16)]
                ),
                patch("labguard.telemetry._memory", return_value=25),
                patch("labguard.telemetry.time.sleep"),
            ):
                collect(path, 2, 1, None, True)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertNotIn("hostname", path.read_text())
            with patch("labguard.telemetry._cpu", return_value=(10, 6)):
                with self.assertRaises(FileExistsError):
                    collect(path, 2, 1, None, True)


if __name__ == "__main__":
    unittest.main()
