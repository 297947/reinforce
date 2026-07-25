# CPU baseline benchmark

Status: **PASS**

| Field | Value |
|---|---:|
| Config | `config/acbr_siqn/phase7_training_evaluation.json` |
| Seed | 71 |
| Device | CPU |
| Environment steps | 4 |
| Optimizer updates | 1 |
| Wall time | 12.697780 s |
| Environment steps/s | 0.315016 |
| Optimizer updates/s | 0.078754 |

This is the fixed smoke baseline used for the first profiling pass. It is not a 500/1000-step production throughput estimate. The formal seed-101 training process remained running and was not stopped or modified.

Detailed component timings are in `baseline_profile/profile_raw.csv` and `profiling_breakdown.csv`.
