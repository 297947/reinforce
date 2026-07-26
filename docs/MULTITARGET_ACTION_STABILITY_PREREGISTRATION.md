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

## Completed three-seed result

Execution status: complete for training seeds 2026, 2027, and 2028. The six
new bounded runs (three methods for seeds 2027/2028) each completed exactly
100,000 environment steps and 23,751 optimizer updates on CPU with three Torch
threads. Every run passed checkpoint reload, finite loss/TD error/gradient,
finite checkpoint tensor, mechanism-variation, multi-target visibility, risk
switch, and response-log audits. No individual 500k training was run.

All rates below use the fixed valid-and-solvable strata: 298 frequent-risk-
ranking scenarios and 226 secondary-after-primary scenarios per checkpoint.

| Method | Seed | Ranking collision | Handoff collision |
|---|---:|---:|---:|
| TMI-IQN | 2026 | 16.78% | 13.27% |
| TMI-IQN | 2027 | 1.34% | 8.41% |
| TMI-IQN | 2028 | 11.41% | 14.16% |
| LOS-IQN | 2026 | 23.83% | 18.14% |
| LOS-IQN | 2027 | 2.35% | 1.77% |
| LOS-IQN | 2028 | 13.76% | 9.73% |
| Speed magnitude | 2026 | 2.01% | 0.88% |
| Speed magnitude | 2027 | 3.69% | 11.50% |
| Speed magnitude | 2028 | 4.03% | 3.10% |

Training-seed means and sample standard deviations are:

| Method | Ranking collision | Handoff collision | Ranking reverse switch | Handoff reverse switch |
|---|---:|---:|---:|---:|
| TMI-IQN | 9.84% ± 7.84% | 11.95% ± 3.10% | 10.26% ± 11.75% | 11.37% ± 11.14% |
| LOS-IQN | 13.31% ± 10.75% | 9.88% ± 8.19% | 16.85% ± 5.73% | 18.64% ± 6.58% |
| Speed magnitude | 3.24% ± 1.08% | 5.16% ± 5.60% | 15.04% ± 11.02% | 15.84% ± 11.95% |

With only three training seeds, two-sided 95% t intervals are wide and can
extend outside the physical `[0,1]` rate range; the machine report preserves
those unbounded intervals rather than presenting clipped intervals as stronger
evidence. These results demonstrate substantial training-seed variance.

### Pre-registered checks

| Check | Evidence | Result |
|---|---|---:|
| All three methods have seeds 2026/2027/2028 | exact seed sets | PASS |
| TMI ranking collision no worse than LOS | 9.84% vs 13.31%; delta -3.47 pp | PASS |
| TMI handoff collision no worse than LOS | 11.95% vs 9.88%; delta +2.06 pp | **FAIL** |
| TMI reverse-switch delta no greater than +2 pp | -6.59/-7.27 pp | PASS |
| TMI future-collision risk AUC at least 0.55 | 0.902/0.846 | PASS |
| Speed-magnitude collision effect at least 5 pp | 6.60/6.78 pp | PASS |

The TMI threat score is therefore informative, and its average reverse-switch
rate is not worse than LOS, but the required per-family collision result is not
robust. TMI beats LOS on ranking in the three-seed mean, while it is worse on
handoff in seeds 2027 and 2028 and in the three-seed mean. The strong seed
dependence across every method also means a single 100k run cannot support a
method-ranking claim.

**Decision: FAIL; `allow_new_500k_training=false`.** The earlier fixed
dangerous-single-mutation gate also remains failed, so this stability sub-gate
could not authorize 500k even if every row above had passed.

Machine-readable evidence:

- `runs/multitarget_action_stability_gate/reports/multiseed_action_stability.json`
- `runs/multitarget_action_stability_gate/seed2027/*/audit.json`
- `runs/multitarget_action_stability_gate/seed2028/*/audit.json`
- per-seed frozen diagnostics under each `diagnostics` directory

## Exact next step

Do not change the TMI core formula or launch 500k. First run a read-only,
scenario-paired handoff failure audit across all three seeds: align TMI and LOS
on identical scenario seeds, compare principal-risk switch timing, primary vs
secondary collision identity, applied-command chronology, lower-tail Q margin,
and the last-10-step risk/action traces. Because TMI already passes the mean
reverse-switch tolerance, only pre-register a shared near-tie stabilization
ablation if that audit shows a causal action-ranking failure. Keep threat
handoff as a separate required stratum; do not average it away with frequent
ranking.

## Urgent bounded intervention

The paired handoff audit found 75 scenarios across seeds 2026/2027/2028 where
TMI collided and LOS did not. Sixty-five of those TMI collisions were with the
primary target. In the last ten steps, TMI retained non-zero risk but divided
requests between opposite yaw directions; this is a risk-to-action consistency
failure, not a missing-target or inactive-risk failure.

The first frozen intervention applied the existing whole-action
`minimum_action_hold_steps=2` and `switch_hysteresis_steps=2` to the seed-2027
TMI checkpoint. It is rejected: handoff collision improved only from 8.41% to
7.52%, while frequent-ranking collision worsened from 1.34% to 4.03%, timeout
rose from 0% to 1.01%, and mean path length rose from 42.42 to 46.77.

The next pre-registered intervention is narrower:
`opposite_yaw_confirmation_steps=2`, with whole-action hold/hysteresis retained
at 1/1. Only a true port-to-starboard or starboard-to-port reversal requires
two consecutive same-sign requests. Speed changes, straight commands,
same-direction soft/hard changes, and emergency interruption remain immediate.
It must first be evaluated read-only on the same seed-2027 checkpoint and the
same 298/226 valid-and-solvable frozen scenarios. It is rejected if it fails to
improve handoff without preserving the original frequent-ranking advantage.
