# Multi-target training gate report

## Decision

**Conclusion C — The multi-target training-distribution defect has been corrected, but the paired 100k gate does not authorize a new 500k formal run.**

No new 500k training was started. The machine-readable decision is
`allow_new_500k_training=false` in
`runs/multitarget_training_gate/reports/multitarget_training_gate_summary.json`.

The gate fails for two measured reasons:

1. On the final 40-episode fixed lightweight suite, TMI-IQN was worse than
   LOS-IQN on `dangerous_single_mutation` collision rate (2/6 versus 1/6).
2. On the randomized valid-and-solvable multi-target strata, TMI-IQN at 100k
   did not beat the frozen old 500k checkpoint. TMI collision rates were
   16.78% versus 5.03% for frequent risk ranking and 13.27% versus 4.42% for
   threat handoff.

The speed-magnitude control was substantially safer at 100k, but it was also
clearly over-conservative on safe changes. This result does not validate the
TMI method and must not be presented as a successful TMI gate.

## Scope and provenance

- Branch: `fix/multitarget-training-gate`
- Base audit commit: `c2688687cb6ec4d4e198eac333e4a93d6c584731`
- Training seed: 2026 for every paired method
- Scenario audit seed: 100000
- Frozen diagnostic seeds: 300000–300599, 300 per family
- Device: CPU, float32; no training render or video
- Old checkpoint: `runs/formal_500k_tmi_seed2026/checkpoints/last.pt`
- Old checkpoint SHA-256:
  `427db3a874e76670d9027f2035eb6ac59b99723b170fb10b7d8903f8c8fee4bd`
- New final checkpoint SHA-256 values:
  - TMI-IQN: `c4c9b28d42a96b9fa38db1c3205bf665f9a969805e49a40093540b64db04b390`
  - LOS-IQN: `47e20658e8f0c7d92e1005bd4d3730e37b83b0dbb6a044d48114af787b3478b0`
  - speed magnitude: `c6b67886e851e9de0f7550f20f48e8a946bdaca57aac24f167da9d3b352bb5c0`

All three paired configurations are identical after resolution except for
`method`, `risk_variant`, and `_config_path`. The equality is enforced by a
regression test. The excluded one-thread LOS run is retained under
`runs/multitarget_training_gate/gate_100k/los_iqn_cpu1_excluded` and is not
used in the comparison.

## Scenario implementation and sampling audit

Both failure cases are now seeded scenario families rather than repeated fixed
geometries. Randomization covers ownship/target position, target speed and
heading, port/starboard mirrors, current, maneuver timing and magnitude,
handoff interval, target count, ranking pattern, and single target maneuvers.
The final training mixture is:

| Family | Configured share | 5000-audit share |
| --- | ---: | ---: |
| stable single | 15% | 15.12% |
| dangerous single mutation | 20% | 20.52% |
| safe change | 15% | 14.40% |
| multi-target mutation | 15% | 15.34% |
| secondary after primary | 15% | 14.76% |
| frequent risk ranking | 10% | 9.66% |
| disturbance/static/boundary | 10% | 10.20% |

The 5000 accepted scenarios required 6040 raw candidates. Validation used
actual simulator rollouts for neutral/direct-to-goal policies, all 15 fixed
actions, and a bounded depth-two sequence fallback. It was not exposed to the
policy, reward, TMI calculation, or method selection.

| Admission measurement | Result | Gate | Pass |
| --- | ---: | ---: | :---: |
| raw danger-valid rate | 100.00% | >= 90% | yes |
| raw finite-action solvable rate | 90.10% | >= 85% | yes |
| raw clearly-unsolvable rate | 1.79% | <= 5% | yes |
| raw invalid-geometry rate | 0.00% | <= 5% | yes |
| adequate response-window rate | 91.19% | diagnostic | yes |
| accepted conflict-valid rate | 100.00% | required | yes |
| accepted solvable rate | 100.00% | required | yes |

Target-count distribution was 2502 one-target, 1631 two-target, and 867
three-target scenarios. Mirror counts were 630 port-to-starboard, 591
starboard-to-port, and 3779 non-mirrored primitives. The full distributions,
handoff intervals, switch counts, trigger times, and response windows are in
the scenario-audit JSON and 300-dpi plots.

## Frozen old-checkpoint diagnosis

The old network was never updated. Each family used 300 unique signatures and
all targets were observed at least once in 100% of episodes. Results below are
for the valid-and-solvable stratum; rate uncertainty is a 95% Wilson interval.

| Family | N | Success | Collision (95% CI) | Intrusion | Effective response | Risk switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frequent risk ranking | 298 | 94.63% | 5.03% (3.06–8.14%) | 14.46% | 1.83 | 1.56 |
| secondary after primary | 226 | 95.58% | 4.42% (2.41–7.97%) | 11.13% | 1.24 | 1.86 |

The original 300/300 failures were therefore not 300 independent failures:
they were deterministic repetitions of one geometry. Randomization disproves
the claimed universal 100% collision rate, while still revealing real residual
failures. In handoff collisions, the old model hit the primary target 6 times
and the secondary target 4 times. The randomized family contained 300/300
danger-valid samples; 298/300 ranking samples and 226/300 handoff samples were
finite-action solvable. All policy comparisons use only the valid-and-solvable
strata, so unsolvable geometry is not counted as a policy failure.

## Observation, risk identity, and failure mechanism

- Secondary-target observation was continuous before primary release in 100%
  of the handoff episodes. The target-set cap did not remove it.
- Slot changes do not own EMA history. EMA state is keyed by stable target ID;
  a regression explicitly reorders observation slots and verifies identity.
- Masks, target IDs, COLREGs labels, per-target terms, and full 15-action values
  are written per step.
- `argmax_i R_i` did switch. The old model averaged 1.56/1.86 risk-target
  switches in the two families; new 100k methods remained in the 1.65–2.07
  range. Handoff switch delay was finite.
- A stale-observation bug was discovered only in the new diagnostic logger at
  step 1486 of the first 20k attempt. The policy state and replay transition
  were already current; the stale object affected logging and caused a
  `KeyError`. It was fixed, covered by a target-ID regression, and the 20k run
  was restarted from step 0. It was not the old policy failure mechanism.

Action oscillation exists, but the evidence does not isolate max aggregation
as its root cause. On valid-and-solvable handoff episodes, oscillation rates
were 10.94% old, 27.53% TMI-100k, 25.77% LOS-100k, and 14.94% speed-100k.
Risk-target switch counts were similar, while collision outcomes differed
strongly. Thus the strongest supported diagnosis is policy learning/risk
calibration and action stability under the revised distribution, not missing
observations, broken target identity, or an intrinsically unsolvable action
space. No TMI core equation or `max_i R_i` aggregation was changed.

## Response-time definitions

First action response is the time from the scripted maneuver event to the
first action different from the pre-event reference that persists for at least
two decision steps. A one-step exploration twitch does not count.

Effective safety response uses the same persistent action change and requires,
within the configured five-step window, at least one sustained improvement in
closing rate, LOS state, predicted minimum distance, or actual distance trend.
It is an auxiliary metric. Missing responses and scenarios without an event
remain explicit missing values. A change in alpha alone is never counted as a
policy response.

## CPU benchmark

Machine: AMD Ryzen 5 5600U-class processor, 6 physical/12 logical cores,
14.88 GB physical memory, PyTorch 2.5.1 CPU.

| Torch threads | Env steps/s | Updates/s | Inference ms | Risk ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 517.91 | 23.55 | 1.317 | 0.329 |
| 2 | 531.96 | 32.33 | 1.073 | 0.388 |
| 3 | 543.91 | 36.42 | 1.028 | 0.368 |
| 4 | 557.22 | 34.25 | 1.340 | 0.385 |

The selected training configuration is three Torch threads, one environment,
no parallel environment backend, batch 64, and an update every four steps.
The environment supplies transitions faster than the optimizer consumes them.
For a short 12-episode evaluation, one worker was fastest at 0.920 episode/s;
two and four workers achieved 0.558 and 0.649 episode/s because Windows spawn
and model-copy overhead dominated. Batch 32 benchmarked faster but was not
adopted because it changes gradient statistics and thus the comparison's
numerical semantics.

## 20k smoke gate

The accepted run started from random initialization and stopped exactly at
20,000 environment steps: 219 episodes, 3751 optimizer updates, replay size
20,000, CPU threads 3. The independent audit passed every check: checkpoint
reload, finite loss/TD error/gradient norm/tensors, nonconstant `m/h/R/alpha`,
both new families sampled, secondary target observed, risk switches logged,
response time recorded, and evaluation isolation. The failed pre-fix logging
attempt is retained separately and excluded.

## Paired 100k gate

All three accepted runs started at step 0 with seed 2026 and stopped exactly at
100,000 steps with 23,751 optimizer updates. TMI completed 1570 episodes, LOS
1572, and speed magnitude 1625. Different episode counts follow from different
policy termination times; the environment-step budget and scenario generator
stream are the controlled quantities.

### Fixed lightweight suite at 100k

This is the same deterministic 40-episode, family-balanced auxiliary suite for
each method. It is small (5–6 episodes per family) and the legacy CSV retained
means but not per-episode uncertainty, so it is not the primary scientific
comparison.

| Method | N | Success | Collision | Timeout | Min distance | Path | Response | Intrusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TMI-IQN | 40 | 85.0% | 12.5% | 2.5% | 5.129 | 39.900 | 0.464 | 11.07% |
| LOS-IQN | 40 | 92.5% | 7.5% | 0.0% | 5.122 | 41.395 | 0.839 | 10.40% |
| speed magnitude | 40 | 100.0% | 0.0% | 0.0% | 8.411 | 54.977 | 3.643 | 2.47% |

On `dangerous_single_mutation` specifically (N=6/method), collisions were
2/6 TMI, 1/6 LOS, and 0/6 speed magnitude. This fails the requested TMI-not-
worse-than-LOS dangerous-mutation condition.

### Randomized multi-target gate at 50k and 100k

The first checkpoint at or above 50k was evaluated for each method: TMI 50,031,
LOS 50,005, speed 50,024. The final checkpoint was exactly 100,000. Values are
collision rates on the same valid-and-solvable seeds.

| Method/checkpoint | Ranking N=298 | Handoff N=226 |
| --- | ---: | ---: |
| TMI 50,031 | 66.78% | 79.20% |
| LOS 50,005 | 71.48% | 58.41% |
| speed 50,024 | 44.30% | 49.12% |
| TMI 100,000 | 16.78% | 13.27% |
| LOS 100,000 | 23.83% | 18.14% |
| speed 100,000 | 2.01% | 0.88% |

The 100k valid-and-solvable results, with Wilson intervals for collision, are:

| Method/family | Success | Collision (95% CI) | Timeout | Intrusion | Min distance | Response | Oscillation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TMI ranking | 79.53% | 16.78% (12.96–21.44%) | 3.69% | 17.38% | 2.787 | 0.639 | 27.32% |
| LOS ranking | 76.17% | 23.83% (19.34–29.00%) | 0.00% | 20.64% | 2.560 | 1.371 | 23.84% |
| speed ranking | 97.99% | 2.01% (0.93–4.32%) | 0.00% | 6.66% | 5.284 | 4.125 | 13.81% |
| TMI handoff | 71.68% | 13.27% (9.46–18.32%) | 15.04% | 18.39% | 3.431 | 0.560 | 27.53% |
| LOS handoff | 81.86% | 18.14% (13.67–23.69%) | 0.00% | 22.59% | 3.308 | 0.771 | 25.77% |
| speed handoff | 99.12% | 0.88% (0.24–3.17%) | 0.00% | 4.46% | 5.203 | 5.197 | 14.94% |

Handoff success (safe outcome plus at least one principal-risk switch) was
60.18% TMI, 60.18% LOS, and 83.63% speed magnitude. Mean principal-risk switch
delay was 2.235, 0.796, and 1.372 decision steps respectively. Handoff
collision target counts were TMI primary 27/secondary 3, LOS primary
40/secondary 1, and speed secondary 2. Most TMI/LOS failures therefore still
hit the primary, not an unobserved secondary.

TMI tail risk was not inert: the tail-Q argmax differed from the full-mean
argmax on 1748/23159 logged multi-target training steps (7.55%). LOS and speed
magnitude differed on 6.71% and 8.54%. The methods are not decision-equivalent.

### Safe-change conservatism at 100k

The same six fixed safe-change scenarios were re-evaluated per episode. The
over-avoidance rule is path length greater than 1.15 times the 40-unit
start-goal chord. Extra navigation time is measured above the theoretical
lower bound of direct travel at configured maximum speed; it is not a claimed
optimal-control baseline.

| Method | Success | Collision | Path | Extra path | Navigation time | Extra time above lower bound | Turn | Speed change | Over-avoidance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TMI | 100% | 0% | 39.718 | 0.089 | 23.500 | 3.500 | 3.811 | 0.733 | 0/6 |
| LOS | 100% | 0% | 40.200 | 0.586 | 22.333 | 2.333 | 4.072 | 0.400 | 0/6 |
| speed magnitude | 100% | 0% | 52.011 | 12.011 | 29.583 | 9.583 | 5.665 | 1.467 | 6/6 |

Speed magnitude is therefore not equivalent to TMI; it is much safer on the
randomized multi-target gate, but its safe-change behavior is materially more
conservative.

## Answers to the required questions

1. **Are the two old failure families solvable?** Mostly, not universally.
   Randomized ranking is 298/300 finite-action solvable; randomized handoff is
   226/300. The admitted 5000 training pool is 5000/5000 solvable.
2. **Did old 300/300 collision come from deterministic repetition?** Yes as an
   evaluation claim: it repeated one geometry, not 300 independent samples.
   The old checkpoint still has nonzero randomized failures (5.03%/4.42%).
3. **Does the secondary target continuously enter state?** Yes, 100% in the
   handoff audit; masks and stable target IDs are correct.
4. **Does the principal risk target switch correctly?** Yes. Switches and
   finite delays are observed; no ID/slot or EMA-identity fault was found.
5. **Is there action oscillation?** Yes, especially in new TMI/LOS at 100k.
   Similar risk-switch counts but different outcomes do not justify changing
   max aggregation by itself.
6. **Which target is hit?** TMI/LOS handoff collisions are predominantly with
   the primary (27/3 and 40/1 primary/secondary); the old checkpoint was 6/4.
7. **Failure class?** Primarily policy learning/risk calibration/action
   stability under the revised distribution. It is not missing observation,
   broken risk identity, or an unsolvable-action-space explanation on the
   reported strata.
8. **How does training target TMI innovation?** It adds 15% handoff and 10%
   ranking-change families with single maneuver innovations, mirrored geometry,
   varied timing/magnitude, close-risk/no-replan and required-replan cases,
   while keeping TMI out of scenario admission.
9. **How is response time defined?** Persistent first action change is primary;
   sustained safety-trend improvement is auxiliary. Alpha change alone is not
   response.
10. **Optimal CPU configuration?** Three Torch threads, one environment,
    serial short evaluation; 6 workers are used only for large independent
    frozen diagnostic batches where spawn cost amortizes.
11. **Did the 20k smoke pass?** Yes, after fixing a diagnostic-only stale
    observation and restarting from step 0.
12. **100k results?** TMI beats LOS on both randomized multi-target collision
    rates, but loses to speed magnitude and does not beat the old 500k model.
    Speed magnitude is safer but over-conservative on safe change.
13. **May a new 500k formal run start?** **No.** Required gate conditions fail.
14. **Formal training order?** None is authorized now. If a later gate passes,
    start TMI, LOS, and speed magnitude from step 0 with matched 500k budgets
    and seed 2026; only then add DQN/IQN-RN/IQN-Fixed/Distance and more seeds.
15. **Should the TMI core structure change now?** No. Evidence is insufficient
    to alter EMA, innovation equations, alpha, IQN, or max aggregation. The next
    bounded work should diagnose action stability/calibration and reproduce
    the 100k ranking with additional seeds before proposing a minimal change.

## Gate checklist

| Condition | Result |
| --- | :---: |
| randomized multi-target families valid | pass |
| 5000 scenario audit | pass |
| danger/solvability geometry gates | pass |
| continuous secondary observation | pass |
| principal-risk switching and EMA identity | pass |
| strict evaluation RNG isolation | pass |
| response time implementation | pass |
| 20k TMI smoke | pass |
| all 100k artifacts finite and reloadable | pass |
| TMI not worse than LOS on dangerous mutation | **fail** |
| TMI clearly better than old 500k on handoff/ranking | **fail** |
| TMI safe-change conservatism | pass |
| speed magnitude non-equivalence | pass |
| TMI risk changes action ranking | pass |

## Artifacts and limitations

Primary artifacts are under `runs/multitarget_training_gate/`:

- `scenario_audit/`: validated 5000-scenario manifest, JSON/Markdown, PNG/PDF.
- `old_checkpoint_diagnostics/`: 600 frozen episodes and per-step traces.
- `cpu_benchmark/benchmark.json`: complete benchmark matrix.
- `smoke_20k/`: accepted from-scratch smoke and machine audit.
- `gate_100k/`: accepted training runs and audits; excluded LOS run is labeled.
- `gate_diagnostics/`: aligned 50k/100k and safe-change frozen evaluations.
- `plots/`: 50k/100k comparison figures in 300-dpi PNG and PDF.
- `reports/multitarget_training_gate_summary.json`: unified gate decision,
  Wilson intervals, sample standard deviations, hashes, and source paths.

Limitations are explicit: only one training seed per method was run; the
fixed-suite family cells contain only 5–6 episodes; no full paper-scale
confidence study or 500k retraining was performed; old 500k results remain
diagnostic rather than formal; no TMI core modification was evaluated. The
reported randomized multi-target strata have per-episode uncertainty in the
machine summary, but the legacy fixed lightweight CSV retained aggregates only.

## Exact next implementation step

Run a bounded, pre-registered multi-seed 100k calibration/action-stability
gate using the unchanged validated scenario pool. First determine why the
speed-magnitude variant separates so strongly and why TMI/LOS oscillation rises
at 100k; do not change max aggregation or start 500k until that gate shows TMI
improvement on dangerous mutation and both randomized multi-target families.

## 2026-07-26 continuation: multi-seed action-stability gate

The exact next step above was executed with the pre-registration committed at
`41330bd` before new training. Seeds 2027 and 2028 were run for TMI-IQN,
LOS-IQN, and speed magnitude at exactly 100k steps each. All six new runs
passed finite-value, exact-budget, mechanism-variation, observation/logging,
checkpoint-tensor, and reload audits. No individual 500k run was started.

Across seeds 2026/2027/2028, mean valid-and-solvable collision rates were:

| Method | Frequent ranking | Threat handoff |
|---|---:|---:|
| TMI-IQN | 9.84% ± 7.84% | 11.95% ± 3.10% |
| LOS-IQN | 13.31% ± 10.75% | 9.88% ± 8.19% |
| Speed magnitude | 3.24% ± 1.08% | 5.16% ± 5.60% |

The pre-registered TMI-vs-LOS collision check passes for frequent ranking
(-3.47 percentage points) but fails for threat handoff (+2.06 points). TMI
future-10-step threat-score AUC passes at 0.902/0.846, its mean reverse-switch
rate is below LOS in both families, and speed magnitude remains non-equivalent
by 6.60/6.78 collision-rate points. Thus the risk signal is informative, but
the required handoff safety result is not robust to training seed.

This continuation supersedes the earlier one-seed limitation and next-step
text above. Detailed per-seed results, t intervals, frozen definitions, exact
commands, and evidence paths are in
`docs/MULTITARGET_ACTION_STABILITY_PREREGISTRATION.md` and
`runs/multitarget_action_stability_gate/reports/multiseed_action_stability.json`.

**Updated decision: FAIL; `allow_new_500k_training=false`.** The next bounded
step is a read-only, identical-scenario handoff failure audit across all three
seeds, aligning principal-risk switches, collision target, applied commands,
lower-tail Q margins, and last-10-step traces. A shared TMI/LOS stabilization
ablation may be pre-registered only if that audit supports it. Threat handoff
must remain a separate required stratum.

## 2026-07-27 target-slot root cause and intervention

The paired failure audit was followed by a stronger counterfactual interface
test. With vessel physics, target values, TMI risk and alpha fixed, reversing
only aligned target rows changed the version-2 TMI greedy action on 40.77%,
41.20%, and 32.01% of multi-target steps for training seeds 2026, 2027, and
2028. Handoff was at least as sensitive as ranking change. The median induced
Q perturbation was 13-17 times the median top-two action gap.

This supersedes the proposed direction-only yaw confirmation rule, which was
withdrawn without execution. The supported intervention is an opt-in shared
per-target MLP with masked sum pooling. It is applied identically to all future
comparison methods, retains an exact `flat` compatibility mode, and changes no
TMI equation, reward, action, scenario, or IQN distributional update.

A from-scratch 20k development smoke stopped exactly at 20,000 steps with 202
episodes and 3,751 finite updates. Its fixed lightweight collision result did
not improve and is not presented as performance evidence. The trained
architecture-version-3 checkpoint passed the decisive invariant: reversing
target rows caused 0/2,998 greedy action changes; median maximum Q difference
was zero and the 95th percentile was `4.77e-7`.

Detailed methods, primary-paper links, commands, artifacts and limitations are
recorded in `docs/TARGET_SET_PERMUTATION_AUDIT.md`.

**Decision remains FAIL; `allow_new_500k_training=false`.** The target-set
intervention is authorized only for a bounded 100k TMI seed-2026 gate followed
by identical frozen evaluation. Matched LOS and speed-magnitude runs are
authorized only if that first run shows a meaningful ranking or handoff
improvement over the flat TMI checkpoint.
