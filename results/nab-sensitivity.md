# NAB paired sensitivity diagnostic

Post-hoc read-only analysis of the archived 7-series result. The
all-series macro metrics remain primary; the omitted-series folds are
influence diagnostics, not threshold tuning, exclusion criteria or new runs.

Input SHA-256: `cd354c051a0f48e634bfe90af213aa6ed61a503464b4933d7cd358a52415bf72`

Rolling MAD → local + global MAD:

- Pooled detected windows: 11/12 → 12/12.
- Pooled false-positive points: 600 → 1,309 (same 29,768 normal points).
- Pooled unmatched alert episodes: 615 → 723.

## Paired series burden

| Series | Detected / true | False-positive points | Unmatched alert episodes |
| --- | ---: | ---: | ---: |
| `realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv` | 2/2 → 2/2 | 22 → 22 | 29 → 29 |
| `realAWSCloudwatch/ec2_cpu_utilization_53ea38.csv` | 2/2 → 2/2 | 48 → 51 | 54 → 65 |
| `realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv` | 2/2 → 2/2 | 99 → 99 | 101 → 101 |
| `realAWSCloudwatch/ec2_network_in_257a54.csv` | 1/1 → 1/1 | 1 → 3 | 6 → 7 |
| `realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv` | 1/2 → 2/2 | 3 → 653 | 3 → 3 |
| `realKnownCause/ambient_temperature_system_failure.csv` | 2/2 → 2/2 | 63 → 63 | 41 → 41 |
| `realKnownCause/cpu_utilization_asg_misconfiguration.csv` | 1/1 → 1/1 | 364 → 418 | 381 → 477 |

## Leave-one-series-out

| Omitted series | Detection (rolling → hybrid) | Macro event F1 (rolling → hybrid) | Δ F1 | Macro false points / 1k normal (rolling → hybrid) |
| --- | ---: | ---: | ---: | ---: |
| None (primary) | 11/12 → 12/12 | 0.12939 → 0.15771 | +0.02833 | 15.71550 → 52.24950 |
| `realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv` | 9/10 → 10/10 | 0.13075 → 0.16380 | +0.03305 | 16.92829 → 59.55128 |
| `realAWSCloudwatch/ec2_cpu_utilization_53ea38.csv` | 9/10 → 10/10 | 0.13946 → 0.17434 | +0.03488 | 15.26609 → 57.69730 |
| `realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv` | 9/10 → 10/10 | 0.14460 → 0.17765 | +0.03305 | 12.00564 → 54.62863 |
| `realAWSCloudwatch/ec2_network_in_257a54.csv` | 10/11 → 11/11 | 0.10929 → 0.14696 | +0.03768 | 18.27080 → 60.76588 |
| `realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv` | 10/10 → 10/10 | 0.09540 → 0.08876 | -0.00664 | 18.14296 → 19.21117 |
| `realKnownCause/ambient_temperature_system_failure.csv` | 9/10 → 10/10 | 0.13614 → 0.16918 | +0.03305 | 16.10546 → 58.72845 |
| `realKnownCause/cpu_utilization_asg_misconfiguration.csv` | 10/11 → 11/11 | 0.15008 → 0.18330 | +0.03322 | 13.28929 → 55.16378 |

False-positive points and unmatched alert episodes are distinct: a matched
alert can include normal points, and separate runs within one annotation
window can be unmatched. These archived counters do not identify human
notifications, alert durations or rates per hour. No claim of statistical
significance, physical fault onset or production performance is made.
