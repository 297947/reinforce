# Phase B performance profiling

Status: **PASS** (profiling completed; no optimization applied)

- Config: `config\acbr_siqn\phase7_training_evaluation.json`
- Environment steps: `4`; optimizer updates: `1`
- Wall time: `14.621473` seconds
- Seed/device: `71` / `cpu`

| Component | Calls | Total (s) | Avg (s) | P50 (s) | P95 (s) | Share |
|---|---:|---:|---:|---:|---:|---:|
| short_term.monte_carlo_risk | 4 | 8.994957 | 2.248739 | 2.229025 | 2.701869 | 64.51% |
| task.loss.backward | 1 | 2.094550 | 2.094550 | 2.094550 | 2.094550 | 15.02% |
| safety_iqn.loss.backward | 1 | 1.951560 | 1.951560 | 1.951560 | 1.951560 | 14.00% |
| long_term.safety_iqn_inference | 4 | 0.823367 | 0.205842 | 0.196660 | 0.317244 | 5.91% |
| environment.step | 4 | 0.040621 | 0.010155 | 0.009425 | 0.013859 | 0.29% |
| observation.construction | 4 | 0.035011 | 0.008753 | 0.007986 | 0.012531 | 0.25% |
| colregs.ranking | 4 | 0.001577 | 0.000394 | 0.000353 | 0.000535 | 0.01% |
| safety_gate | 4 | 0.001554 | 0.000388 | 0.000369 | 0.000529 | 0.01% |
| replay.sample | 1 | 0.000098 | 0.000098 | 0.000098 | 0.000098 | 0.00% |
| replay.write | 4 | 0.000029 | 0.000007 | 0.000006 | 0.000012 | 0.00% |
| belief.update | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| candidate.action_generation | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| action_conditioned.transition | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| checkpoint.save | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| cpu_gpu.transfer | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |

The component total is the sum of independently wrapped boundaries and is not a wall-clock decomposition; nested calls can overlap in this table.
No formal Monte Carlo sample count, horizon, CVaR threshold, safety threshold, action mapping, residual artifact, or manifest was changed.
