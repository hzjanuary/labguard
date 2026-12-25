# Evaluation protocol

1. Fix the training boundary before fitting. Synthetic runs use the first 50%
   of each trace. The official TSB-AD case uses the filename cutoff exactly as
   the upstream reader slices its training prefix.
2. Split that prefix chronologically into 75% fitting and 25% calibration.
   Fit means, scales and trainable parameters only on the fitting segment.
   A marked anomaly in the designated clean prefix fails the run instead of
   silently deleting rows or filtering them based on labels.
3. Build causal windows wholly within one partition. With window length 16,
   the first 15 points of each partition are warm-up. The report records
   how many labelled test points were excluded for warm-up. Every score is
   aligned to the right edge. Neural shuffling is limited to fitting windows.
4. Freeze each threshold at the higher empirical 99th percentile of its normal
   calibration scores. Alert only on strict exceedance. Ties can make the
   calibration alert fraction smaller than 1%. The test alert rate is not
   controlled at 1%. Test labels never affect model fitting or thresholds.
5. Report raw point precision/recall/F1, AP, AUROC and false positive rate.
   Events are contiguous positive runs. Chronological one-to-one overlap
   matches each alert to at most one true event and vice versa. No point
   adjustment fills missed points. Report event precision/F1/recall, unmatched
   alerts and delay from event onset to the first overlapping alert point.
   Delay is reported only for hits; read it alongside recall. No denominator
   returns JSON null. Non-binary, missing or non-vector labels are rejected
   rather than silently treated as positive (or negative).
   New reports additionally record contiguous false-positive segments
   (runs of predicted positive points that are actually normal), the
   longest such segment in samples (zero if none), and alert occupancy
   (the fraction of all scored points predicted anomalous). A matched alert
   may contain multiple false-positive segments; these are distinct from
   unmatched alert events. For example, a single matched alert spanning
   two anomaly points and five normal points has zero unmatched alert
   events but five false-positive points. These measures complement event
   matching, not replace it, and do not modify any detector or calibration
   threshold. Previous published reports predate these additive fields.
6. Synthetic telemetry has a defined one-minute cadence; only it reports
   false alert episodes per hour of scored time and delay in seconds. TSB-AD
   delays use samples, not inferred minutes.
7. After warm-up, time 30 calls for single already prepared windows and report
   p50/p95 in µs. The timer excludes loading, constructing windows, fitting
   and sampling sensors. This is an indicative CPU measurement, not SLA evidence.
8. Report unweighted means and sample SD across available per-series values.
   Seeds and model configuration are fixed; this is not hyperparameter search.

## Baselines

- Isolation Forest: 100 seeded trees, up to 256 fit windows per tree, scored
  on the flattened common window. Higher score means more anomalous.
- Dense autoencoder: a tanh bottleneck of at most 12 units, linear decoder,
  squared reconstruction loss, endpoint residual at evaluation.
- LSTM: a single 12-unit hidden/cell state reset per window. It predicts the
  endpoint using only previous rows. The anomaly residual is available when
  that endpoint is observed. NumPy code uses full BPTT and Adam; a
  finite-difference test checks the analytical gradient.
- Rolling MAD: training-free reference using preceding samples’ median,
  normalized MAD and a fixed 0.15 standardized-unit scale floor. Score is the
  largest standardized sensor residual. It adapts to persistent shifts.

The neural models use eight epochs and mini-batches of 64. CPU timings include
implementation overhead; this is not an optimized recurrent framework.

## External case and limitations

The [official TSB-AD dataset README](https://github.com/thedatumorg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/Datasets/README.md)
documents download and filename conventions. We use one official NAB Facility
example from the benchmark authors, with our own chronological protocol.
The original [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) and
its [license file](https://github.com/numenta/NAB/blob/master/LICENSE.txt) are
separate from LabGuard. TSB-AD states that its Apache-2.0 grant applies to
curation; its per-source overview describes individual source terms separately.
We do not redistribute any third-party series or CSV. Check the relevant
original source terms before extending the study.

The [official paper](https://papers.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)
uses VUS-PR in its leaderboard. LabGuard does not implement VUS-PR or claim
to reproduce that leaderboard. A single univariate real-data example cannot
establish generalization to CPU/RAM/temperature in a home lab. Our multichannel
events are synthetic, annotated by construction. Do not assume real data has
a confirmed clean prefix.
