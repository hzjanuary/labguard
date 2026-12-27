import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from labguard.nab_sensitivity import MODELS, render, summarize


ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "results/nab-real-holdout.json").read_bytes()
RDS = "realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv"
ASG = "realKnownCause/cpu_utilization_asg_misconfiguration.csv"


class NABSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(RAW)

    def test_frozen_cohort_and_primary(self):
        self.assertEqual(
            hashlib.sha256(RAW).hexdigest(),
            "cd354c051a0f48e634bfe90af213aa6ed61a503464b4933d7cd358a52415bf72",
        )
        result = summarize(self.report)
        primary = result["all_series"]
        self.assertEqual(len(result["per_series"]), 7)
        self.assertEqual(
            {row["series"] for row in result["per_series"]},
            {fold["omitted"] for fold in result["leave_one_out"]},
        )
        a, b = (primary[model] for model in MODELS)
        self.assertEqual((a["detected_events"], b["detected_events"]), (11, 12))
        self.assertEqual((a["true_events"], b["true_events"]), (12, 12))
        self.assertEqual((a["fp"], b["fp"]), (600, 1309))
        self.assertEqual((a["normal_points"], b["normal_points"]), (29768, 29768))
        self.assertEqual((a["false_alarm_events"], b["false_alarm_events"]), (615, 723))
        for model in MODELS:
            macro = self.report["macro_by_series"][model]
            self.assertAlmostEqual(primary[model]["macro_event_f1"], macro["event_f1"]["mean"])
            self.assertAlmostEqual(
                primary[model]["macro_false_points_per_1000_normal"],
                macro["false_alarms_per_1000_normal_points"]["mean"],
            )

    def test_influence_and_distinct_burdens(self):
        result = summarize(self.report)
        rows = {row["series"]: row for row in result["per_series"]}
        rds_a, rds_b = (rows[RDS][model] for model in MODELS)
        self.assertEqual((rds_a["fp"], rds_b["fp"]), (3, 653))
        self.assertEqual((rds_a["false_alarm_events"], rds_b["false_alarm_events"]), (3, 3))
        self.assertEqual((rds_a["detected_events"], rds_b["detected_events"]), (1, 2))
        rds_source = next(row for row in self.report["per_series"] if row["series"] == RDS)
        self.assertEqual(rds_source["models"]["rolling_mad"]["detection_delays_samples"], [100])
        self.assertEqual(rds_source["models"]["local_global_mad"]["detection_delays_samples"], [100, 190])
        asg_a, asg_b = (rows[ASG][model] for model in MODELS)
        self.assertEqual((asg_a["false_alarm_events"], asg_b["false_alarm_events"]), (381, 477))
        self.assertEqual((asg_a["detected_events"], asg_b["detected_events"]), (1, 1))
        for fold in result["leave_one_out"]:
            a, b = (fold["summary"][model] for model in MODELS)
            if fold["omitted"] == RDS:
                self.assertEqual((a["detected_events"], b["detected_events"]), (10, 10))
                self.assertEqual((a["true_events"], b["true_events"]), (10, 10))
                self.assertAlmostEqual(a["macro_event_f1"], .09539728, places=7)
                self.assertAlmostEqual(b["macro_event_f1"], .08876081, places=7)
                self.assertEqual((a["fp"], b["fp"]), (597, 656))
                self.assertEqual((a["false_alarm_events"], b["false_alarm_events"]), (612, 720))
            else:
                self.assertGreater(b["macro_event_f1"], a["macro_event_f1"])

    def test_order_invariant_and_checked_in_report(self):
        digest = hashlib.sha256(RAW).hexdigest()
        expected = render(self.report, digest)
        reverse = copy.deepcopy(self.report)
        reverse["per_series"].reverse()
        self.assertEqual(render(reverse, digest), expected)
        self.assertEqual((ROOT / "results/nab-sensitivity.md").read_text(), expected)
        proc = subprocess.run(
            [sys.executable, "-m", "labguard.nab_sensitivity",
             "results/nab-real-holdout.json"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertEqual(proc.stdout, expected)

    def test_reject_duplicate_and_unpaired_denominators(self):
        duplicate = copy.deepcopy(self.report)
        duplicate["per_series"].append(duplicate["per_series"][0])
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize(duplicate)
        self.report["per_series"][0]["models"]["rolling_mad"]["tn"] += 1
        with self.assertRaisesRegex(ValueError, "denominators"):
            summarize(self.report)


if __name__ == "__main__":
    unittest.main()
