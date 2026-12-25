# LabGuard

LabGuard compares offline anomaly detectors for CPU utilization, RAM utilization,
and temperature. It is a small, reproducible ML research project, not a production
monitor. It runs on an ordinary CPU and does not require an account, GPU, or
service credentials.

- **Trainable models:** Isolation Forest, dense autoencoder, and a NumPy LSTM
  one-step forecaster.
- **Simple comparator:** causal rolling median/MAD, using only earlier samples.
- **Evidence:** three seeded synthetic multichannel streams, one public
  TSB-AD-U NAB Facility example, and a frozen seven-series real NAB holdout,
  with no third-party rows in this repository.

## Reproduce locally

Python 3.12; the exact runtime dependency set is in `requirements.txt`.
The synthetic SVG chart uses NumPy and the Python standard library only.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m labguard synthetic --output artifacts/synthetic.json --plot artifacts/synthetic.svg
```

The default seeds are 7, 19 and 43, with 2,048 rows each. Preprocessing and
model fitting use the earliest fitting block only. A later normal block is
reserved for the frozen threshold; the test block is untouched during
training/calibration. All detectors use aligned causal windows. See the
[protocol, model settings and metric definitions](docs/methodology.md).

### Official TSB-AD example

Download this single CSV from the benchmark authors or use your own separately
downloaded archive. Keep the official filename so the CLI can read its training
cutoff. The file is not tracked or downloaded automatically.

```sh
mkdir -p data
name=001_NAB_id_1_Facility_tr_1007_1st_2014.csv
curl --fail --location \
  "https://raw.githubusercontent.com/thedatumorg/TSB-AD/2d7471eb05d94061bdb5ffbbc38741201124e9e9/Datasets/TSB-AD-U/$name" \
  --output "data/$name"
printf '%s  %s\n' 'e3e67660bbaa840ef24e70b38f0b384d41c7e2bce71bf0edbab65565a40a7584' "data/$name" | sha256sum --check
python -m labguard tsb "data/$name" --output artifacts/tsb-ad-nab.json
```

This is one univariate Facility series (4,031 samples, official train cutoff
1,007), not the full benchmark or a reproduction of the official leaderboard.
The reader also accepts compatible multivariate TSB-AD CSVs with a binary
`Label` column, finite numeric features, and a clean training prefix. Delay on
external CSVs is in samples, not assumed time units.

## Results from the recorded CPU run

**Synthetic (macro mean over three traces).**

| Method | Point AP | Point F1 | Event recall | Event F1 | False alerts/hr | Delay (s) | p95 score (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 0.328 | 0.174 | 0.333 | 0.261 | 0.396 | 820.000 | 309.016 |
| Dense autoencoder | 0.873 | 0.808 | 1.000 | 0.413 | 0.892 | 0.000 | 2.663 |
| LSTM forecaster | 0.895 | 0.819 | 1.000 | 0.551 | 0.694 | 0.000 | 11.191 |
| Rolling MAD | 0.290 | 0.312 | 1.000 | 0.460 | 0.892 | 0.000 | 8.400 |

**TSB-AD-U NAB (one held-out trace).**

| Method | Point AP | Point F1 | Event recall | Event F1 | False points / 1,000 normal | Delay (samples) | p95 score (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 0.106 | 0.097 | 1.000 | 0.056 | 121.155 | 45.000 | 413.016 |
| Dense autoencoder | 0.162 | 0.101 | 1.000 | 0.130 | 13.128 | 33.000 | 0.198 |
| LSTM forecaster | 0.160 | 0.084 | 1.000 | 0.194 | 8.252 | 62.000 | 8.429 |
| Rolling MAD | 0.136 | 0.077 | 1.000 | 0.158 | 12.003 | 32.000 | 0.368 |

See the complete [synthetic report](results/synthetic.json) and the
[official-sample report](results/tsb-ad-nab.json) for per-series counts,
thresholds, splits, timings, and exclusions. New runs additionally report
alert occupancy and contiguous normal-only false-positive segments, so a long
matched alarm cannot hide its false-positive span. The archived reports are
unchanged. Timing is one machine’s
single-window inference cost, excluding feature-window construction and fit.
The synthetic rates use a simulated one-minute sample interval. A median delay
of zero among hits does **not** mean every event was detected.

![Generated synthetic CPU, RAM and temperature and measured held-out anomaly scores against four frozen calibration thresholds. Orange bands mark injected events.](results/synthetic-window.svg)

## New real-series holdout

The [NAB holdout study](docs/nab-holdout.md) compares five detectors on seven
previously untested server/equipment series. A fit-only global MAD combined
with causal rolling MAD detects 12/12 annotated events (rolling MAD: 11/12)
and improves macro event F1 from 0.129 to 0.158, but increases false-point
burden. The frozen results include all four original baselines, three
explicit chronology exclusions, per-series/source-group metrics and
checksum-pinned reproduction instructions. This is not an official benchmark
score; existing default methods and previously recorded reports are unchanged.

## Optional local telemetry capture

The benchmark does not read host telemetry by default. This Linux-only command
explicitly collects local CPU/RAM samples. A temperature column is optional and
requires a sensor zone that you have verified for your CPU.

```sh
mkdir -p data
python -m labguard collect --confirm-local --samples 60 --interval 2 --output data/telemetry.csv
# Add --thermal-zone 0 only if it is the sensor you intend to measure.
```

The collector opens a new private file, never overwrites or uploads, and does
not assign anomaly labels to real data. Do not commit or share local traces.
See [SECURITY.md](SECURITY.md). LabGuard code is [MIT licensed](LICENSE);
third-party datasets retain their original terms and are not redistributed.
