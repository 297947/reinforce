# F01–F30 formula traceability matrix — post-remediation

Audit target: the complete working tree on branch `fix/formal-conformance`.
Mathematical source: root `formal_method_spec.md`. Production code is never
imported by the independent expressions under `audit_tests/reference/`.
Deterministic tolerances are `atol=1e-8, rtol=1e-6` for float64 and
`atol=1e-5, rtol=1e-4` for float32.

| ID | Production location and interface | Implemented expression / shapes | Independent evidence and error | Runtime path | Status |
| --- | --- | --- | --- | --- | --- |
| F01 | `belief/mode_filters.py::gaussian_log_likelihood`; residual `[4]`, covariance `[4,4]` → scalar | Full Gaussian log density with SPD flooring | `F01_F06_belief_reference.csv`; max abs/rel `0/0` | Belief update | PASS |
| F02 | `belief/mode_filters.py::student_t_log_likelihood`; residual/scale → scalar | Multivariate Student-t UNKNOWN likelihood in posterior normalization | Same CSV; error `0`; heavy-tail property passes | Belief update | PASS |
| F03 | `belief/duration_model.py::DurationAwareTransitionModel.matrix`; durations `[6]` → `[6,6]` | Duration changes diagonal persistence and renormalized off-diagonal mass | Same CSV; error `0`; valid duration matrices differ | Belief and future predictor | PASS |
| F04 | `belief/open_set_filter.py::OpenSetManeuverFilter.update`; prior/likelihood `[6]` → posterior `[6]` | Normalized Bayesian posterior | Same CSV; max abs `3.47e-17`, rel `8.77e-16` | Every observation update | PASS |
| F05 | `OpenSetManeuverFilter.update`; joint `[6,6]` → switch scalar | `1-trace(xi)` | Same CSV; max abs `1.67e-16`, rel `4.18e-15`; C01 | Belief summary and encoder | PASS |
| F06 | `OpenSetManeuverFilter._summarize`; mixture tensors → mean `[4]`, covariance `[4,4]` | Within-mode plus between-mode covariance | Same CSV; max abs `2.22e-16`, rel `5.78e-16` | Sampler and policy encoder | PASS |
| F07 | `environment/action_space.py::DiscreteManeuverSpace`; `risk/candidate_rollout.py::rollout_all` | `3×5=15` candidates; each positions `[H,2]`, headings/speeds `[H]` | Action/rollout tests | Short-term risk | PASS |
| F08 | `risk/candidate_features.py::build_sequence`; scene + candidate → target feature sequence `[H,19]` | DCPA, TCPA, bearing and context recomputed at every future step | `F08_step_features.csv`; finite and action/step distinct | F09 transition cache | PASS |
| F09 | `belief/action_conditioned_transition.py`; `future_mode_predictor.py::_transition_cache` | Per-step `softmax(log Π0 + bounded residual)`; forward KL `KL(P||Π0)` | `F09_action_transition.csv`; max abs `9.8355e-08`, rel `5.3301e-07`; C04 PASS | Residual trainer and target sampler | PASS |
| F10 | `future_mode_predictor.py::sample_sequences`; uniforms → modes `[L,H]` | Duration-dependent categorical transition at every step | Fixed seed sequence contains four switches | Target sampler | PASS |
| F11 | `risk/ship_domain.py::intrusion_severity`; `short_term_risk.py::_target_costs` | Explicit world/body conversion; ahead/aft/port/starboard select formal radii | `F11_ship_domain.csv`; max abs/rel `0/0`; four-quadrant tests | Predicted and actual risk | PASS |
| F12 | `short_term_risk.py::_target_costs`; `[L,H]` → `[L,H]` | `lambda_domain*relu(1-d)^2 + lambda_hit*I` | `phase8_formal_conformance.csv`; max abs/rel `0/0` | `G_H(a)` | PASS |
| F13 | `short_term_risk.py::_aggregate_target_costs`; `[N,L,H]` → `[L,H]` | Stable `logsumexp(eta*cost,target)/eta`; max/sum only explicit ablations | Same CSV; max abs/rel `0/0` | Default `G_H(a)` aggregation | PASS |
| F14 | `short_term_risk.py::_static_costs`; distances `[H]` → cost `[H]` | `lambda_static*relu(1-d/dsafe)^2`, exactly zero outside | Same CSV; max abs/rel `0/0` | `G_H(a)` | PASS |
| F15 | `short_term_risk.py::_evaluate_one`; per-step `[L,H]` → samples `[L]` | `sum_k gamma^(k-1)(dynamic+static)` | `F15_F17_short_risk.csv`; exact | Short gate diagnostics | PASS |
| F16 | `risk/cvar.py::upper_tail_cost_cvar`; samples `[L]` → scalar | Mean of largest `ceil((1-beta)L)` costs | Same CSV; exact | `A_H` | PASS |
| F17 | `short_term_risk.py::_evaluate_one`; collision `[L,H]` → scalar | `mean(any(collision,axis=1))` | Same CSV; exact | `A_H` | PASS |
| F18 | `environment/acbr_env.py::_navigation_breakdown`; transition/action → scalar reward | Correct signal separation; smoothness is the sum of squared normalized physical longitudinal/yaw command changes | `F18_navigation_reward.csv`; references `[0,-0.025,-0.05]`, production identical, max abs/rel `0/0` | Task replay target | PASS |
| F19 | `environment/acbr_env.py::_safety_breakdown`; realized post-step state → scalar | Collision plus squared asymmetric-domain intrusion plus gated squared CPA term | `F19_actual_cost.csv`; max abs/rel `0/0`; C08 invariant | Replay `actual_safety_cost` and safety IQN | PASS |
| F20 | `policy/task_dueling_dqn.py`; embedding `[B,E]` → Q `[B,15]` | Scalar dueling Double DQN | `F20_task_dqn.csv`; max abs `1.49e-08`, rel `1.16e-07` | Task training and action tie-break | PASS |
| F21 | `policy/safety_iqn.py::quantile_huber_loss`; predicted `[B,N,1]`, target `[B,N',1]` → scalar | Mean over both predicted and target quantile dimensions | `phase8_formal_conformance.csv`; reference `0.2054166663`, production `0.2054166794`, abs `1.3057e-08`, rel `6.3564e-08` | Safety-IQN training | PASS |
| F22 | `policy/safety_iqn.py::upper_tail_cvar`; embedding → risk `[B,15]` | Taus sampled in `[beta,1]`, then quantile mean | `F22_upper_tail_cvar.csv`; exact interval/reference | `A_L` | PASS |
| F23 | `policy/decision_gate.py::select`; short risk/collision `[15]` → mask | Exact threshold conjunction | `F23_F28_decision_gate.csv`; C05 | Online gate | PASS |
| F24 | Same; long risk `[15]` → mask | Exact long threshold | Same CSV | Online gate | PASS |
| F25 | Same; masks → safe indices | Exact `A_H ∩ A_L`, no weighted sum | Same CSV; C05 | Online gate | PASS |
| F26 | Same; safe/rule vectors → eligible indices | Minimum rule-score band only inside safe set | Same CSV; C06 | Online gate | PASS |
| F27 | Same; eligible Q → action | Maximum task Q only inside rule-preferred safe set | Same CSV; C05/C06 | Online gate | PASS |
| F28 | Same; three violations `[15]` → action | Argmin of maximum normalized violation; deterministic `1e-9` tie band is inside float64 audit tolerance | Same CSV; C07 exact case | Empty-safe fallback | PASS |
| F29 | `colregs/candidate_compliance.py::CandidateComplianceEvaluator.evaluate`; candidate ownship `[H,*]`, target samples `[L,H,*]`, responsibility, phase → scalar | `mean_l I_comp(X_i^(l,a),X_o^(a),resp,phase)` with configured canonical timing/direction thresholds | `F29_candidate_compliance.csv`; references `[1,0,1]`, production `[1,0,1]`, max abs/rel `0/0` | Per-action contexts → COLREGs score | PASS |
| F30 | `policy/decision_gate.py::Phase5DecisionCoordinator.decide`; scene/replay → risk vectors/masks/action | Complete belief→transition→trajectory→`G_H`→`A_H` and actual-cost→IQN→`A_L` chains, followed by intersection/rule/Q selection | C01, C04, C08, C09 PASS | Training collection and inference | PASS |

## Status counts

- PASS: 30
- PARTIAL: 0
- FAIL: 0
- NOT TESTED: 0 at formula level

Weighted mathematical conformance:

```text
30 PASS / 30 = 100.0 / 100
```
