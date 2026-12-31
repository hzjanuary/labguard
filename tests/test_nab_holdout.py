import copy
import csv
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from labguard.benchmark import evaluate_series
from labguard.data import synthetic
from labguard.nab_holdout import MANIFEST_SHA256, LocalGlobalMAD, contains_prior_signature, prefix_digest, read_series, run


class LocalGlobalMADTests(unittest.TestCase):
    def test_persistent_shift_retains_global_signal(self):
        model = LocalGlobalMAD()
        model.fit(np.zeros((12, 16, 1)))
        x = np.full((1, 16, 1), 6.0)
        self.assertEqual(model.score(x)[0], 40.0)
        self.assertEqual(model.score(np.zeros((1,16,1)))[0], 0.0)

    def test_fit_robust_location_and_causal_scoring(self):
        model = LocalGlobalMAD()
        rng = np.random.default_rng(3)
        data = rng.normal(size=(70, 1))
        windows = np.lib.stride_tricks.sliding_window_view(data, 16, axis=0).swapaxes(1,2)
        model.fit(windows)
        np.testing.assert_allclose(model.location, np.median(data, axis=0))
        first = model.score(windows[:4])
        later = windows[4:].copy() + 1000
        np.testing.assert_allclose(first, model.score(np.concatenate((windows[:4],later)))[:4])

    def test_extension_cannot_override_existing_baseline(self):
        with self.assertRaisesRegex(ValueError, "cannot replace"):
            evaluate_series(synthetic(7,1024),16,0.01,7,1,
                            extra_models={"rolling_mad": LocalGlobalMAD()})


class NABTests(unittest.TestCase):
    def test_timestamp_windows_inclusive_and_fixed_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "trace.csv")
            times = [datetime(2020, 1, 1) + timedelta(minutes=i) for i in range(512)]
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp","value"])
                writer.writerows((t.isoformat(), i) for i,t in enumerate(times))
            def annotations(start,end):
                return {"trace.csv": [[times[start].isoformat(), times[end].isoformat()]]}
            series, reason = read_series(path, "trace.csv", annotations(150,160))
            self.assertIsNone(reason)
            self.assertEqual(series.train_end,128)
            self.assertEqual(int(series.labels.sum()),11)
            self.assertEqual(series.labels[150],1)
            self.assertEqual(series.labels[160],1)
            self.assertEqual(read_series(path,"trace.csv",annotations(3,4))[1],
                             "annotated_event_in_first_25_percent")
            with path.open("a", newline="") as f:
                csv.writer(f).writerow((times[-1].isoformat(), 3))
            self.assertEqual(read_series(path,"trace.csv",annotations(150,160))[1],
                             "nonfinite_or_nonmonotonic_timestamp")

    def test_old_trace_signature_detected_even_with_leading_rows(self):
        signature = np.arange(10, dtype=float)
        with patch("labguard.nab_holdout.PRIOR_PREFIX_DIGEST", prefix_digest(signature)):
            self.assertTrue(contains_prior_signature(np.r_[-99.,signature,123.]))
            self.assertFalse(contains_prior_signature(signature+0.1))

    def test_published_report_matches_manifest_and_macro(self):
        base = Path(__file__).resolve().parents[1] / "results"
        manifest = json.loads((base / "nab-holdout-manifest.json").read_text())
        measured = json.loads((base / "nab-real-holdout.json").read_text())
        self.assertEqual(measured["source_manifest"], manifest)
        rows = measured["per_series"]
        excluded = measured["excluded_series"]
        self.assertEqual(len(rows), 7)
        self.assertEqual(len(excluded), 3)
        self.assertEqual(
            set(r["series"] for r in rows + excluded), set(manifest["series"])
        )
        self.assertEqual(sum(r["test_windows"] for r in rows), 34004)
        for model, metrics in measured["macro_by_series"].items():
            self.assertAlmostEqual(
                metrics["event_f1"]["mean"],
                float(np.mean([r["models"][model]["event_f1"] for r in rows]))
            )
        self.assertEqual(sum(r["models"]["local_global_mad"]["detected_events"] for r in rows), 12)

    def test_frozen_manifest_binds_hashes_before_source_reads(self):
        base = Path(__file__).resolve().parents[1] / "results"
        manifest = json.loads((base / "nab-holdout-manifest.json").read_text())
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), MANIFEST_SHA256)
        with patch("labguard.nab_holdout.digest") as source_digest:
            altered = copy.deepcopy(manifest)
            altered["series"][next(iter(altered["series"]))] = "0" * 64
            with self.assertRaisesRegex(ValueError, "frozen"):
                run(Path("unused"), altered)
            altered = copy.deepcopy(manifest)
            altered["labels_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "frozen"):
                run(Path("unused"), altered)
            source_digest.assert_not_called()
            source_digest.return_value = "0" * 64
            reordered = dict(reversed(list(manifest.items())))
            reordered["series"] = dict(reversed(list(manifest["series"].items())))
            with self.assertRaisesRegex(ValueError, "annotation checksum"):
                run(Path("unused"), reordered)
            source_digest.assert_called_once_with(Path("unused/labels/combined_windows.json"))

    def test_manifest_rejects_changed_candidate_set(self):
        with self.assertRaisesRegex(ValueError, "frozen"):
            run(Path("."), {"nab_commit":"wrong", "series":{}})


if __name__ == "__main__":
    unittest.main()
