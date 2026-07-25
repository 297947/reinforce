# Phase B performance profiling

Status: **PASS** (profiling completed; no optimization applied)

- Config: `config\pilot\small_pilot_v1.json`
- Environment steps: `2`; optimizer updates: `0`
- Wall time: `7.613195` seconds
- Seed/device: `101` / `cpu`

| Component | Calls | Total (s) | Avg (s) | P50 (s) | P95 (s) | Share |
|---|---:|---:|---:|---:|---:|---:|
| short_term.monte_carlo_risk | 2 | 7.583713 | 3.791856 | 3.791856 | 3.805259 | 99.57% |
| environment.step | 2 | 0.016195 | 0.008098 | 0.008098 | 0.008185 | 0.21% |
| observation.construction | 2 | 0.013253 | 0.006626 | 0.006626 | 0.006775 | 0.17% |
| long_term.safety_iqn_inference | 2 | 0.001976 | 0.000988 | 0.000988 | 0.001349 | 0.03% |
| safety_gate | 2 | 0.000716 | 0.000358 | 0.000358 | 0.000369 | 0.01% |
| colregs.ranking | 2 | 0.000711 | 0.000356 | 0.000356 | 0.000405 | 0.01% |
| replay.write | 2 | 0.000009 | 0.000004 | 0.000004 | 0.000004 | 0.00% |
| belief.update | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| candidate.action_generation | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| action_conditioned.transition | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| replay.sample | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| task.loss.backward | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| safety_iqn.loss.backward | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| checkpoint.save | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |
| cpu_gpu.transfer | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00% |

The component total is the sum of independently wrapped boundaries and is not a wall-clock decomposition; nested calls can overlap in this table.
No formal Monte Carlo sample count, horizon, CVaR threshold, safety threshold, action mapping, residual artifact, or manifest was changed.
