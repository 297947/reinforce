# Phase B final training decision

Status: `PASS-A` for implementation integrity, with a strict training-coverage
limitation. This is not a scientific performance validation.

## Evidence reviewed

- Formal run: `pilot_results/phase_b_formal_seed101`.
- Checkpoint: `step_000020000.pt`, SHA256 ID recorded above.
- Formal evaluation: 30 episodes in `full_evaluation.json`.
- New read-only trace diagnosis: `artifacts/phase_b_diagnosis/timeout_step_diagnostics.csv` and `timeout_episode_details.json`.
- Curriculum implementation: `acbr_siqn/training/curriculum.py`.
- Resume/checkpoint implementation: `acbr_siqn/training/phase7_runner.py` and `checkpointing.py`.

## Answers to the required questions

1. **Head-on 5/5 timeout:** the trace does not show a collision or a permanently empty short-term safe set. `A_H` averaged 14.90/15, `A_safe` averaged 14.19/15, and the empty-safe-set fraction was 4.75%. The executed policy was dominated by action 2 (maintain + straight; 559/1200 steps), with distance-to-goal decreasing by about 31.1 but not reaching the goal within 240 steps. The evidence supports insufficiently learned navigation progress/goal completion, with occasional long-term-gate fallback, rather than a primary safety-gate total rejection.
2. **Starboard crossing 5/5 timeout:** `A_H` was 15/15 on average and `A_safe` 14.33/15; empty-safe-set fraction was 3.75%. Action 2 dominated even more strongly (925/1200 steps). Distance-to-goal decreased by about 31.7, but all episodes hit the time limit. This is primarily undertrained task navigation/action preference, not safety-gate starvation.
3. **Task conservatism vs gate replacement:** the gate is active but not globally replacing the task network. Requested/resolved mismatch was 14.67% head-on and 10.25% starboard; emergency fallback was 2.5% and 0%. The dominant action is usually already selected/resolved, so the main issue is conservative/undertrained task behavior, not wholesale gate replacement.
4. **`A_H`, `A_L`, `A_safe`:** not intrinsically abnormal. `A_H` is nearly all actions; `A_L` is the limiting set, and `A_safe` equals the intersection as required. Empty sets occur intermittently, not persistently.
5. **Long-term CVaR:** trace evidence shows intermittent long-term rejection and empty-set fallback, but no evidence of system-wide collapse. A numeric overestimation diagnosis cannot be made from the current payload because per-step quantile distributions are not archived.
6. **COLREGs phase exit:** no phase-machine deadlock was found. Head-on traces progress through responsibility/normal/emergency/no-risk; starboard traces progress through responsibility/normal/no-risk. The terminal timeout happens after the encounter phase has cleared.
7. **Goal recovery after conflict:** not achieved reliably. Both scenarios remain time-limited despite substantial distance reduction; this is consistent with insufficient task learning and/or the configured 240-step evaluation horizon, not a proven phase-machine lock.
8. **Reward scale/sign:** the environment code keeps navigation reward separate from actual safety cost. The configuration uses goal progress scale 1.0, goal completion 100.0, time cost -0.1, energy 0.02, and smoothness 0.05. No sign/merging defect was found in this audit; a full component breakdown is not present in the current trace payload.
9. **Action mapping:** configuration and traces are consistent: 15 actions, 3 longitudinal commands × 5 yaw commands; action 2 corresponds to maintain + straight under the configured row-major mapping. No mapping inversion was found.
10. **Curriculum at 20k:** `single_nominal`, because the real boundary is 0; `mode_switch` starts at 100,000 and `mixed_traffic` at 300,000.
11. **Resume curriculum:** correct. The loader restores step 20,000 and validates the saved stage against the schedule.
12. **Checkpoint completeness:** model, target model, optimizers, residual model, replay, environment, phase state, RNGs, normalization metadata, config, and step counters are present. No resume defect found.
13. **Problem classification:** primarily training insufficiency plus a lack of intermediate evaluation; not an identified implementation or configuration correctness failure. The long-term gate contributes occasional fallback but is not the dominant cause.
14. **Model change:** no model architecture change is justified by this evidence.
15. **Training schedule change:** no immediate schedule/configuration change is justified before a controlled intermediate evaluation. Continuing from the checkpoint is technically valid.
16. **Continue to 50,000:** permitted under PASS-A, but only with the same evaluation protocol at 50k and an independently preserved output directory.
17. **Directly to 100,000:** not permitted by this decision. First evaluate the 50k checkpoint and apply the documented gate.
18. **Phase C/D:** not permitted. The project instructions require stopping after this diagnosis unless an explicit continuation flag is provided.

## Decision

`PASS-A`: no clear implementation error was found; the dominant issue is that
20,000 steps remain in `single_nominal` and are not enough to establish the
desired navigation behavior. It is technically valid to resume from 20k to
50k, using a new output directory and the same seed/config/residual artifact,
then rerun the fixed 30-episode evaluation. It is **not** valid to claim paper
performance, start Phase C/D, launch seeds 102/103, or jump directly to 100k
from this report.

No training was started automatically by this task.
