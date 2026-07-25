# Phase B performance profiling

Status: **PASS** (profiling completed; no optimization applied)

- Config: `config\acbr_siqn\phase7_training_evaluation.json`
- Environment steps: `4`; optimizer updates: `1`
- Wall time: `12.697780` seconds
- Seed/device: `71` / `cpu`

| Component | Calls | Total (s) | Avg (s) | P50 (s) | P95 (s) | Share |
|---|---:|---:|---:|---:|---:|---:|
| short_term.monte_carlo_risk | 4 | 7.430589 | 1.857647 | 1.842342 | 2.284032 | 60.33% |
| task.loss.backward | 1 | 2.440506 | 2.440506 | 2.440506 | 2.440506 | 19.81% |
| safety_iqn.loss.backward | 1 | 1.930101 | 1.930101 | 1.930101 | 1.930101 | 15.67% |
| long_term.safety_iqn_inference | 4 | 0.432938 | 0.108234 | 0.086955 | 0.212145 | 3.51% |
| environment.step | 4 | 0.042539 | 0.010635 | 0.010927 | 0.012115 | 0.35% |
| observation.construction | 4 | 0.036489 | 0.009122 | 0.009180 | 0.010727 | 0.30% |
| safety_gate | 4 | 0.001889 | 0.000472 | 0.000470 | 0.000532 | 0.02% |
| colregs.ranking | 4 | 0.001820 | 0.000455 | 0.000446 | 0.000608 | 0.01% |
| replay.sample | 1 | 0.000128 | 0.000128 | 0.000128 | 0.000128 | 0.00% |
| replay.write | 4 | 0.000027 | 0.000007 | 0.000006 | 0.000008 | 0.00% |
| belief.update | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| candidate.action_generation | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| action_conditioned.transition | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| checkpoint.save | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| cpu_gpu.transfer | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |

The component total is the sum of independently wrapped boundaries and is not a wall-clock decomposition; nested calls can overlap in this table.
No formal Monte Carlo sample count, horizon, CVaR threshold, safety threshold, action mapping, residual artifact, or manifest was changed.
