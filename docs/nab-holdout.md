# NAB real-series chronological holdout (2026-12-25)

This is an **external real-series diagnostic**, not the official NAB or TSB-AD
leaderboard. It extends the one previously reported TSB-AD-U NAB example with
a new, frozen set of source time-series. The two strata are groups within the
same upstream corpus, not independent benchmark datasets. All metrics and
detector settings from the prior synthetic and TSB reports are unchanged.

## Source and reproducibility

Source: the [NAB corpus](https://github.com/numenta/NAB/tree/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140)
at commit `ea702d75cc2258d9d7dd35ca8e5e2539d71f3140`; the original
[data descriptions](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/README.md),
[MIT repository license](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/LICENSE.txt)
and [official annotation windows](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/labels/combined_windows.json)
are separate from LabGuard. We use only published numerical server and
equipment metrics, not user-specific or personal telemetry. No raw data or
annotation rows are redistributed. The manifest pins the bytes of all ten
preselected CSV files and the label file. The loader first checks a pinned
SHA-256 of the manifest in canonical JSON form (sorted keys and compact
separators), then verifies the source files against those exact hashes.
Changing a source file and its manifest hash therefore cannot silently
substitute a different cohort. Source bytes were additionally verified
against the Git blobs at the pinned revision.

Select five AWS metric series (three distinct EC2 CPU streams, one network
and one RDS CPU stream), a disk-write series, and four known-cause equipment
or server failure streams by source/metric before comparing model scores.
The final seven eligible series consist of five AWS CloudWatch streams and
two known-cause streams. Three fixed candidates have invalid timestamp order
and are explicitly excluded: disk write has 11 adjacent duplicate timestamps,
request latency has 11, and machine temperature has one decreasing timestamp.
Rows are never re-sorted, dropped, or repaired. The fixed prior TSB-NAB
pilot signature is checked across candidate sequences; no exact match was
found. This is a conservative numerical overlap check, not proof of source
independence or deduplication of all related telemetry.

Reproduce locally with the existing exact Python dependency lock. The
following clones the public upstream Git objects into the ignored local data
directory, keeping LabGuard's public tree free of third-party CSV files.

```sh
git clone --filter=blob:none --no-checkout https://github.com/numenta/NAB.git data/nab
pin=ea702d75cc2258d9d7dd35ca8e5e2539d71f3140
git -C data/nab fetch --depth=1 origin "$pin"
git -C data/nab checkout "$pin" -- labels/combined_windows.json \
  $(python -c 'import json; print(" ".join("data/"+p for p in json.load(open("results/nab-holdout-manifest.json"))["series"]))')
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m labguard.nab_holdout --nab-dir data/nab --output artifacts/nab-holdout.json
```

This command checks source checksums before scoring and never downloads
or modifies datasets itself. Use an unused output path. No external service
or GPU is required.

## Protocol

- Each previously unseen source series is a separate holdout group, with its
  first 25% reserved as an earlier, clean fit/calibration prefix. Within that
  block, the first 75% fits transforms/model parameters; the last 25%
  calibrates the score threshold at 1% upper tail. Exclude annotated anomalies
  in that prefix, invalid chronology, insufficient windows, the previous
  signature, or no held-out anomaly points. No thresholds are selected on
  test labels. Only the later block is scored (15 warm-up points omitted
  for the 16-point window).
- NAB's closed annotation windows become binary point labels, and consecutive
  annotated points become events. These are **annotation windows**, not precise
  physical anomaly onset/offset times. Raw point AP, F1 and one-to-one event
  overlap metrics follow [LabGuard's protocol](methodology.md); this intentionally
  does not reproduce NAB's weighted scoring. Event detection delay is in
  samples, not seconds, and computed only among detected events.
- Four existing baselines retain eight epochs, seed 7, and window length 16.
  The fifth candidate takes the maximum of rolling MAD and a robust global
  absolute deviation relative to the fit-only median and MAD (same fixed 0.15
  standardized-unit floor). It can preserve evidence for sustained level
  shifts after the local median adapts. Its threshold is calibrated on the
  same earlier block as every comparator. No candidate settings were tuned
  against the disclosed holdout.
- The run used one CPU affinity slot on an AMD EPYC 9V45 shared Linux VM,
  with one-thread BLAS/scikit-learn settings, Python 3.12.16, NumPy 2.3.5
  and scikit-learn 1.8.0. Per-model timings are wall-clock measurements of
  30 single-window inference calls **after warm-up**, excluding model fit,
  data loading and feature window construction. Treat differences as
  indicative, not a hardware SLA or statistical speed guarantee.

## Measured evidence

7 eligible series, 45,477 raw samples, 34,004 scored test windows and 12
scored annotated events. Macro means are unweighted by series size. See
[raw aggregate and per-series results](../results/nab-real-holdout.json)
and the [frozen checksum manifest](../results/nab-holdout-manifest.json).
No individual observation or score vector is included.

| Method | Point AP | Point F1 | Event recall (macro) | Event F1 | False points / 1k normal | p95 single window (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 0.327 | 0.267 | 0.929 | 0.111 | 168.5 | 2429.5 |
| Dense autoencoder | 0.244 | 0.208 | 0.929 | 0.061 | 139.4 | 8.0 |
| LSTM forecaster | 0.262 | 0.247 | 1.000 | 0.163 | 152.0 | 334.3 |
| Rolling MAD | 0.155 | 0.033 | 0.929 | 0.129 | 15.7 | 25.1 |
| Local + global MAD | 0.210 | 0.109 | 1.000 | 0.158 | 52.2 | 90.8 |

The candidate improves point AP and event F1 relative to rolling MAD and
detects all 12 scored annotated events instead of 11. Its false-positive
point burden rises substantially, however, and it has higher single-window
cost. LSTM retains slightly higher macro event F1; Isolation Forest has
higher point AP. The candidate is not uniformly best across series or source
groups; the JSON includes both macro source-group summaries and all
per-series metrics so this tradeoff remains visible. A sustained alert may
overlap an annotation window without pinpointing the true onset.

### Post-hoc paired sensitivity (archived counters only)

The [reproducible diagnostic](../results/nab-sensitivity.md) preserves the
all-seven primary macro table and computes every leave-one-series-out fold.
Run `python -m labguard.nab_sensitivity results/nab-real-holdout.json`
to regenerate the diagnostic without running detectors or accessing data.

The RDS CPU series is the only source of incremental detections: 1/2 → 2/2
windows, with the additional recorded delay of 190 samples relative to the
annotation window, not physical onset. Omitting it solely as a sensitivity
check leaves both detectors hitting 10/10 windows and reduces macro event F1
from 0.09540 to 0.08876. The other six omissions retain a positive candidate
F1 difference. This identifies the influence of one trace, not a reason to
exclude it from the primary result.

Pooled false-positive points rise from 600 to 1,309 across 29,768 normal
points; RDS contributes 650 of the 709 additional points (91.7%). Its unmatched
alert episodes nonetheless remain 3 → 3. Pooled unmatched episodes increase
from 615 to 723; the ASG misconfiguration series accounts for 96 of those
108 additional episodes (88.9%) with unchanged window detection. These pooled
integer counts are separate from the unweighted per-series rates in the
primary table. A matched run may include normal points, and an unmatched run
can overlap an already matched annotation. Neither archived counter measures
real human notifications or time-normalized paging overhead. The current archive
does not contain pointwise predictions needed to recover false-positive
segment lengths introduced by later scoring code.

These data are univariate, come from one corpus, and represent a small,
correlated sample of telemetry types. Thresholds calibrated on the short
early block need not maintain their nominal false-positive rate during
distribution shift. No confidence interval or statistical significance
claim is made. This study is an empirical ablation, not evidence of
production readiness or generalization to multivariate home labs.
The existing default detector set and reported pilot results stay unchanged.
