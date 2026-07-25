# Phase B performance profiling

Status: **PASS** (profiling completed; no optimization applied)

- Config: `config\acbr_siqn\phase7_training_evaluation.json`
- Environment steps: `4`; optimizer updates: `1`
- Wall time: `16.709185` seconds
- Seed/device: `71` / `cpu`

| Component | Calls | Total (s) | Avg (s) | P50 (s) | P95 (s) | Share |
|---|---:|---:|---:|---:|---:|---:|
| short_term.monte_carlo_risk | 4 | 11.155745 | 2.788936 | 2.842693 | 3.698688 | 68.23% |
| safety_iqn.loss.backward | 1 | 2.475350 | 2.475350 | 2.475350 | 2.475350 | 15.14% |
| task.loss.backward | 1 | 1.626229 | 1.626229 | 1.626229 | 1.626229 | 9.95% |
| long_term.safety_iqn_inference | 4 | 1.029490 | 0.257373 | 0.257371 | 0.502406 | 6.30% |
| environment.step | 4 | 0.033047 | 0.008262 | 0.007792 | 0.010260 | 0.20% |
| observation.construction | 4 | 0.028000 | 0.007000 | 0.006635 | 0.008719 | 0.17% |
| colregs.ranking | 4 | 0.001674 | 0.000419 | 0.000315 | 0.000673 | 0.01% |
| safety_gate | 4 | 0.001386 | 0.000346 | 0.000357 | 0.000413 | 0.01% |
| replay.sample | 1 | 0.000128 | 0.000128 | 0.000128 | 0.000128 | 0.00% |
| replay.write | 4 | 0.000029 | 0.000007 | 0.000004 | 0.000014 | 0.00% |
| belief.update | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| candidate.action_generation | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| action_conditioned.transition | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| checkpoint.save | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| cpu_gpu.transfer | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |

The component total is the sum of independently wrapped boundaries and is not a wall-clock decomposition; nested calls can overlap in this table.
No formal Monte Carlo sample count, horizon, CVaR threshold, safety threshold, action mapping, residual artifact, or manifest was changed.
