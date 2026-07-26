# Multi-target action-stability gate pre-registration

Status: frozen before launching training seeds 2027 and 2028. This document
extends the rejected 500k decision in `MULTITARGET_TRAINING_GATE_REPORT.md`;
it does not authorize a 500k experiment and does not alter TMI, max-risk
aggregation, reward, network architecture, or the 15-action grid.

## Purpose and bounded scope

The seed-2026 paired 100k gate showed that TMI-IQN outperformed LOS-IQN on the
two randomized multi-target collision metrics, while the speed-magnitude
ablation was substantially safer but over-avoided safe changes. The next gate
tests whether those observations persist across training seeds and whether the
TMI/LOS failures are associated with unstable action ranking rather than an
inactive threat score.

The complete training-seed set is `[2026, 2027, 2028]`. Each seed uses the same
validated 5,000-scenario manifest, training budget, network, optimizer, replay
contract, evaluation seeds, and CPU thread count across all three methods. The
only method differences are `method` and `risk_variant`. Seeds 2027/2028 save
periodic checkpoints every 50k rather than every 10k to reduce disk use; this
does not enter environment sampling, inference, replay, or optimization.

## Frozen analysis definitions

The machine-readable source of truth is
`configs/multitarget_action_stability_gate.yaml` (schema version 1). The
analysis uses only valid, dangerous, solvable, non-invalid frozen scenarios.

- Future-collision label: the episode terminates in collision within the next
  10 environment steps.
- Threat discrimination: rank AUC of bounded threat score `R`; `R` is not
  treated as a collision probability, so no probability-ECE claim is made.
- Risk near-tie: top-two per-target risk gap no greater than 0.02.
- Q near-tie: top-two lower-tail action-Q gap no greater than 1% of the best
  absolute lower-tail Q.
- Risk/action coupling: an action switch at the risk-target switch or within
  the following two steps.
- Reverse switch: consecutive non-zero applied yaw commands with opposite
  signs.
- A-B-A oscillation: action at step `t` equals `t-2` and differs from `t-1`.
- Collision-window contrast: reverse/action-switch rate in future-collision
  steps minus the rate in all other logged steps.

Trace-integrity thresholds (at least 200 valid-and-solvable episodes and 1,000
steps per family, both future-collision labels present, finite required
metrics) authorize only the additional bounded 100k seeds. They do not decide
algorithm performance.

## Frozen performance gate

The three-seed result is acceptable only if all configured sources complete
and the following pre-registered conditions are evaluated without post-hoc
threshold changes:

1. TMI mean collision rate is not above LOS in either multi-target family.
2. TMI reverse-switch rate is at most 0.02 above LOS.
3. TMI future-collision threat AUC is at least 0.55.
4. The speed-magnitude collision-rate effect is at least 0.05 in one family,
   confirming it is not an equivalent implementation.

The fixed dangerous-single-mutation and safe-change gates remain binding from
the earlier report. Passing this action-stability analysis alone is
insufficient to authorize 500k.

## Pre-training evidence from seed 2026

`runs/multitarget_training_gate/reports/action_stability_seed2026.json` passed
all trace-integrity checks. TMI future-collision AUC was 0.8769 for frequent
risk ranking and 0.8644 for threat handoff, while its reverse-switch rates were
0.2372 and 0.2406. The corresponding LOS rates were 0.1941 and 0.2172. TMI
lower-tail Q was near-tied in 0.7495 and 0.7764 of logged steps. These are
diagnostic observations from one training seed, not multi-seed conclusions.

## Commands

```powershell
.\.venv\Scripts\python.exe analyze_action_stability.py `
  --source tmi_iqn:2026=runs\multitarget_training_gate\gate_diagnostics\tmi_iqn_100000 `
  --source los_iqn:2026=runs\multitarget_training_gate\gate_diagnostics\los_iqn_100000 `
  --source speed_magnitude:2026=runs\multitarget_training_gate\gate_diagnostics\speed_magnitude_iqn_100000 `
  --output runs\multitarget_training_gate\reports\action_stability_seed2026.json
```

