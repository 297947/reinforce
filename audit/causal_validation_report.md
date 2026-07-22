# C01–C09 causal validation report — post-remediation

All probes use fixed seeds. Monte Carlo action comparisons use common random
numbers where applicable. Raw values are in
`evidence/C01_C09_causal_tests.csv`; nested traces are in
`integration_test_results.txt`.

| Test | Status | Observed result |
| --- | --- | --- |
| C01 mode-switch propagation | PASS | In the scripted CV→CT_RIGHT sequence, `P(CV)` fell from `0.99939255` to `5.0024e-06`, `P(CT_RIGHT)` rose to `0.99985134`, and the switch peak occurred near the scripted change. Candidate risk ranking changed. |
| C02 isolated outlier | PASS | UNKNOWN temporarily reached `1.0`; after continued CV observations, `P(CV)=0.99944232`, so the outlier did not create a permanent false switch. |
| C03 unseen maneuver | PASS, implementation stress only | The held-out generator raised UNKNOWN from `0.1` to `0.57609560`; dangerous-action risk increased by `2.22499702`. This is not a trained generalization claim. |
| C04 genuine action conditioning | PASS | After 100 audit-only in-memory supervised updates on four explicit schema-v2 records, common-random-number candidates produced transition-matrix difference `0.0032637967` and target-trajectory mean difference `0.0013269541`. No artifact was saved. |
| C05 dual-gate intersection | PASS | Only action index `2`, safe on both timescales, was selected. |
| C06 COLREGs ordering | PASS | Rule-disfavored high-Q action was excluded; index `2` won inside the preferred safe subset. |
| C07 emergency fallback | PASS | Normalized maxima `[2.0,1.5,3.2]` selected exact argmin index `1`. |
| C08 no repeated prediction charging | PASS | Changing horizon, sample count and short-term beta left the fixed realized one-step cost unchanged; max error `0`. |
| C09 runtime dependency | PASS | Controlled belief, transition, sampler, short-risk, long-risk, COLREGs and task-Q interventions all changed the final action. |

## C09 isolated final-action changes

| Intervention | Selected actions |
| --- | --- |
| Belief output | `5 → 14` |
| Future transition output | `14 → 0` |
| Target trajectory sampler | `0 → 14` |
| Short-term risk | `0 → 1` |
| Safety-IQN long risk | `0 → 1` |
| COLREGs score | `0 → 14` |
| Task Q | `0 → 14` |

The belief intervention changed short-risk values by up to
`5.9957533786`; transition/sampler interventions changed them by up to
`14.2018910355`.

## Training-signal causal chain

```text
actual post-transition state
  -> ACBREnv.actual_safety_cost
  -> replay Transition.actual_safety_cost
  -> safety-IQN Bellman target
  -> SafetyCostIQN
  -> upper-tail long risk
  -> A_L
  -> A_safe
```

Predicted `short_term_cvar` remains a replay diagnostic and is not used as the
one-step Bellman cost.

## Score

```text
9 PASS / 9 = 100.0 / 100
```
