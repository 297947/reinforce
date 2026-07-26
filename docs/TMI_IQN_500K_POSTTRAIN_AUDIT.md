# TMI-IQN 500K post-training audit

> Status: the 500k run is computationally complete and reproducible, but the checkpoint is **not frozen as the formal seed2026 result** because strict evaluation RNG isolation failed in the source commit and two deterministic multi-target stress cases collide in every repetition.

## 1. Git, runtime and immutable inputs

- Source commit: `e0f72f1a0364adf9e9f71aa1fc0c9d894449aaaa` on `fix/tmi-iqn-training-v2`.
- Audit branch: `audit/tmi-iqn-500k-results`.
- Checkpoint SHA-256: `427db3a874e76670d9027f2035eb6ac59b99723b170fb10b7d8903f8c8fee4bd`.
- Python/PyTorch: 3.12.13 / 2.5.1+cpu; configured CPU threads: 1.
- Method/risk/seed: `tmi_iqn` / `tmi` / 2026.

## 2. Checkpoint reload

A fresh Python process loaded checkpoint format 1, architecture 2, and replay format 1. The online network, target network, optimizer, replay, TMI state, scenario sampler and Python/NumPy/Torch random states are present. All checkpoint tensors are finite.

The network input is **162**, not the obsolete 122 dimensions; the final linear head exposes **15 actions**. Global step=500000, episode record=9231, optimizer updates=123751, epsilon=0.050.

The exact 50-case fixed evaluation was reconstructed from the validated manifest and re-run with epsilon 0 and inference mode. Every persisted metric reproduced exactly (all numerical differences were 0): success 1.000, collision 0.000, mean minimum center distance 5.630, path length 39.839, safety-domain intrusion rate 0.02360.

## 3. Data finiteness and consistency

- Parsed 11 CSV/JSON/JSONL/log/YAML files with 0 parse errors.
- `evaluations.csv` has 50 explicit `NaN` response-time values because the training-time fixed evaluator did not implement response-time measurement. These are missing metrics, not numerical training failures.
- `train_episodes.csv` has empty maneuver trigger fields only for non-maneuver scenarios; all required reward/loss/TD-error/gradient/risk/distance/path values are finite.
- Episode rows=9231; numbering, step monotonicity and inter-row step continuity pass; summed steps and final step both equal 500000.
- Update rows=123751, exactly matching the warm-up/train-frequency schedule expectation 123751.
- Mean/median/min/max episode record length: 54.17 / 50 / 19 / 160. This explains 500k / 9231 = 54.17 steps per record.
- Normal completed records have exactly one of success/collision/timeout. Record 9231 has none because the exact environment-step budget cut it off at step 500,000; it must be classified as `budget_cutoff`, not success.

## 4. Evaluation isolation code audit

No evaluation path calls replay insertion, optimizer step, epsilon scheduling, global-step advancement or training-environment EMA. Each episode creates its own environment and TMI tracker. However, the source `select_action` consumed one NumPy exploration RNG draw even when epsilon was zero, so training-time evaluations changed the later exploration random stream. The audit branch fixes this by bypassing the RNG at epsilon 0 and adds a regression test. The checkpoint's frozen evaluation remains numerically unchanged, but the source run fails the strict isolation criterion and is retained as development evidence.

## 5. Convergence and 750k decision

There are 50 fixed evaluation points. Over the last 10: success=1.000±0.000, collision=0.000±0.000, reward=132.523±0.140 with slope 0.0019/evaluation, and path length=40.470±0.302.
Minimum distance fell over the last 10 (slope -0.0914) while intrusion rose slightly (slope 0.0021), so safety did not monotonically improve. The training curve is nevertheless essentially plateaued: **choice A for training sufficiency**. Extending only this model to 750k is not justified and is unlikely to repair a scenario-coverage failure. If any budget is changed later, all learned methods must use the same budget.

## 6. Fixed evaluation by family

| Family | Episodes | Success | Collision | Min distance | Intrusion rate | Path length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dangerous_closing | 9 | 1.000 | 0.000 | 5.423 | 0.0000 | 40.363 |
| dangerous_turn | 9 | 1.000 | 0.000 | 4.625 | 0.0840 | 39.603 |
| disturbance | 8 | 1.000 | 0.000 | 6.575 | 0.0000 | 39.788 |
| multi_target_mutation | 8 | 1.000 | 0.000 | 3.624 | 0.0417 | 40.538 |
| safe_change | 8 | 1.000 | 0.000 | 8.157 | 0.0000 | 38.948 |
| stable_single | 8 | 1.000 | 0.000 | 5.527 | 0.0114 | 39.756 |

Every family is 100% successful, but each has only 8 or 9 episodes. This balanced set is much stronger than an easy-family-dominated aggregate, yet too small to establish rare-event safety.

## 7. Zero-learning environment difficulty

| Policy | Episodes | Success | Collision | Timeout | Min distance | Intrusion rate | Path length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random | 500 | 0.000 | 0.140 | 0.860 | 6.230 | 0.0529 | 21.045 |
| direct_to_goal | 500 | 0.600 | 0.400 | 0.000 | 2.574 | 0.1808 | 29.948 |
| hold_course | 500 | 0.520 | 0.400 | 0.080 | 2.572 | 0.1672 | 39.136 |
| random_network | 300 | 0.020 | 0.060 | 0.920 | 6.464 | 0.0663 | 40.080 |

The 40% collision rates of direct-to-goal and hold-course, zero random success, and 2% untrained-network success show that the fixed pool is not trivially solved. The learned model's 100% therefore reflects learning on this pool, but not broad multi-target robustness.

## 8. Innovation, far-range and unseen stress tests

| Category | Scenario | Nominal episodes | Success | Collision | Post-event collision | Min distance | Intrusion | Response |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| conventional | constant_head_on | 300 | 1.000 | 0.000 | 0.000 | 5.583 | 0.0000 | nan |
| conventional | normal_crossing | 300 | 1.000 | 0.000 | 0.000 | 7.410 | 0.0000 | nan |
| conventional | normal_overtaking | 300 | 1.000 | 0.000 | 0.000 | 3.900 | 0.1818 | nan |
| conventional | stable_multi_target | 300 | 1.000 | 0.000 | 0.000 | 3.157 | 0.0435 | nan |
| sudden_dangerous | immediate_reverse_turn | 300 | 1.000 | 0.000 | 0.000 | 5.635 | 0.0222 | 1.500 |
| sudden_dangerous | one_dangerous_among_many | 300 | 1.000 | 0.000 | 0.000 | 2.760 | 0.3393 | 2.000 |
| sudden_dangerous | sudden_accelerate_approach | 300 | 1.000 | 0.000 | 0.000 | 5.239 | 0.0000 | 1.500 |
| sudden_dangerous | sudden_restore_course | 300 | 1.000 | 0.000 | 0.000 | 9.958 | 0.0000 | 2.000 |
| sudden_dangerous | sudden_turn_toward | 300 | 1.000 | 0.000 | 0.000 | 9.932 | 0.0000 | 5.000 |
| sudden_safe | sudden_decelerate | 300 | 1.000 | 0.000 | 0.000 | 4.903 | 0.0000 | 0.000 |
| sudden_safe | sudden_stop | 300 | 1.000 | 0.000 | 0.000 | 4.984 | 0.0000 | 0.500 |
| sudden_safe | sudden_turn_away | 300 | 1.000 | 0.000 | 0.000 | 11.630 | 0.0000 | 3.000 |
| sudden_safe | turn_then_depart | 300 | 1.000 | 0.000 | 0.000 | 11.116 | 0.0000 | 0.500 |
| far_anomaly | far_accel_decel | 300 | 1.000 | 0.000 | 0.000 | 4.607 | 0.0000 | 0.500 |
| far_anomaly | far_frequent_turn | 300 | 1.000 | 0.000 | 0.000 | 16.479 | 0.0000 | 0.500 |
| far_anomaly | far_snaking | 300 | 1.000 | 0.000 | 0.000 | 3.794 | 0.0385 | 0.500 |
| far_anomaly | far_stop_go | 300 | 1.000 | 0.000 | 0.000 | 4.301 | 0.0392 | 0.500 |
| unseen | cooperative_to_noncooperative | 300 | 1.000 | 0.000 | 0.000 | 7.410 | 0.0000 | 1.500 |
| unseen | unseen_accel_turn | 300 | 1.000 | 0.000 | 0.000 | 4.845 | 0.0909 | 0.000 |
| unseen | unseen_left_right | 300 | 1.000 | 0.000 | 0.000 | 5.664 | 0.0000 | 0.500 |
| unseen | unseen_random_turns | 300 | 1.000 | 0.000 | 0.000 | 9.156 | 0.0000 | 1.000 |
| unseen | unseen_snaking | 300 | 1.000 | 0.000 | 0.000 | 5.389 | 0.0000 | 1.000 |
| unseen | unseen_stop_go | 300 | 1.000 | 0.000 | 0.000 | 4.229 | 0.0000 | 3.000 |
| multi_target | bilateral_approach | 300 | 1.000 | 0.000 | 0.000 | 4.792 | 0.1364 | nan |
| multi_target | compressed_channel | 300 | 1.000 | 0.000 | 0.000 | 2.557 | 0.3061 | nan |
| multi_target | frequent_risk_ranking | 300 | 0.000 | 1.000 | 1.000 | 1.487 | 0.2667 | nan |
| multi_target | secondary_after_primary | 300 | 0.000 | 1.000 | 1.000 | 1.213 | 0.1667 | 0.500 |

The catalog uses zero spawn jitter and deterministic target behaviors. Thus each scenario's 300 seeds reproduce one geometry/trajectory; nominal N=300 but effective independent geometry count is approximately 1. These runs are valid deterministic regression/mechanism tests, not 300 independent safety trials.

The decisive failures are `frequent_risk_ranking` and `secondary_after_primary`: both collide in 300/300 deterministic repetitions after the maneuver. Multi-target aggregate success is 0.50 and collision is 0.50. The current policy therefore does not satisfy the requested unseen/multi-threat robustness condition.

## 9. TMI mechanism evidence

Equal-current-state history pairing keeps relative position/velocity identical. Stable history gives R=0.2083, alpha=0.8125; just-changed history gives R=0.3005, alpha=0.7296. This verifies that history changes the risk path beyond the instantaneous state.
Across 100 high-risk states, alpha=0.7 changed the selected action in 14.0% and alpha_min in 44.0%. Across 100 low-risk states the corresponding forced-intervention rates were 10.0% and 26.0%. Ranking changes were near universal, so the IQN has not collapsed to a mean-only value network. The stronger high-risk action effect supports mechanism activity, but the low-risk sensitivity warns that artificially lowering alpha can alter benign decisions; deployed low-risk states normally keep dynamic alpha near 1.
The paired turn-toward/turn-away traces have similar finite-difference velocity-change magnitudes (0.0787 vs 0.0787). Immediately after the event, toward gives R=0.0120, alpha=0.9892, while away gives R=0.0087, alpha=0.9922. This is directional evidence rather than magnitude-only detection.
For every far-range trace step whose minimum target distance exceeds `d_activate`, maximum R is zero and minimum alpha is 1.0; motion innovation may exist internally but is suppressed by distance/threat gating. Some named far scenarios later enter the activation region, so their full-episode path changes cannot be interpreted as purely far-range behavior.
The 5,000-scenario training manifest contains only `SINGLE_MANEUVER` and `CV` target behavior templates (3,612 and 3,551 target instances). `UNSEEN_TEST_BEHAVIOR` is absent, so the catalog's unseen mechanism is not a copied training template, although deterministic geometry still limits generalization evidence.

## 10. Interpretation of mean minimum distance 5.63

Positions live in a configured 50.0×50.0 simulator map; no physical unit label is declared, so 5.63 must be reported in **simulator position units**, not silently called metres. Ownship/target collision radii are 0.8 each (center-distance collision threshold about 1.6), `d_safe`=3.0, risk activation distance=15.0, goal radius=2.0, and asymmetric domain radii are fore/aft/port/starboard=6.0/3.0/4.0/5.0.

A mean minimum center distance of 5.63 is 1.88× `d_safe` and 3.52× the nominal collision-center threshold, but it is not uniformly outside the asymmetric ship domain. The final fixed evaluation still has a 2.36% mean step-level domain-intrusion rate despite zero collision.

## 11. Freeze decision and next experiments

**Final choice: B — structure/checkpoint are loadable and the fixed pool is nontrivial, but the result remains a development result rather than formal seed2026.** The reason is not that the fixed pool is globally easy; it is that strict evaluation RNG isolation failed in the source run, the fixed family sample is small, deterministic 300-repeat tests lack independent geometry variation, and two multi-target stress cases fail completely.

Direct answers:

- Is the 500k training valid? **Computationally yes**: complete, finite, internally consistent and exactly reloadable. **Scientifically not yet sufficient as the final paper claim.**
- Can it be the formal seed2026 checkpoint? **No; retain it as a development checkpoint.**
- Is 100% success credible? **Credible only for the exact 50-case fixed pool; not credible as a general dynamic/multi-target success claim.**
- Is 500k sufficient? **Yes for convergence of this setup; no for coverage/robustness validation.**
- Extend to 750k? **No.** Fix isolation and scenario coverage first; extra steps on the same distribution do not address the demonstrated failures.
- What trains next? **Do not launch another long run yet.** First add stochastic, paired variants of the failing multi-target cases and re-run the corrected isolation path. Once the gate passes, train **LOS-IQN first**, then the ordinary speed-magnitude IQN; these are the closest innovation controls. Afterward run DQN, IQN-RN, IQN-Fixed and Distance-IQN, then add at least two TMI seeds, all at the same budget.

## 12. Known limitations

- Specialized 300-repeat scenarios are deterministic and do not provide independent confidence intervals.
- Training-time response time is missing (`NaN`); only the specialized evaluator measures it.
- Two requested composite unseen behaviors are represented by the closest available catalog mechanisms rather than a newly authored multi-switch behavior generator.
- No new training or post-fix 500k rerun was performed in this audit.
- The alpha intervention samples states from the configured catalog; it establishes decision sensitivity, not collision-causal benefit.
- Full-repository pytest collection is blocked by the pre-existing missing `acbr_siqn/training/experiment_runner.py`, already documented in `docs/TMI_IQN_AUDIT.md`; the TMI-focused suite is run separately.

## 13. Reproduction commands

```powershell
.\.venv\Scripts\python.exe audit_tmi_500k.py static
.\.venv\Scripts\python.exe audit_tmi_500k.py reload
.\.venv\Scripts\python.exe audit_tmi_500k.py baselines
.\.venv\Scripts\python.exe audit_tmi_500k.py scenarios --scenario-category sudden_dangerous --episodes-per-scenario 300
.\.venv\Scripts\python.exe audit_tmi_500k.py alpha
.\.venv\Scripts\python.exe -m pytest -q
```

Figures and machine-readable evidence are under `runs/audit_formal_500k_tmi_seed2026`; the source training directory was not modified.
