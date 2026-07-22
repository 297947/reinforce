# AGENTS.md

## 1. Project mission

This repository is being extended from the original ICRA 2024 multi-robot distributional reinforcement learning navigation project into a research implementation of:

**ACBR-SIQN: Action-Conditioned Belief-Risk Safety Implicit Quantile Network**

The target research problem is not generic obstacle avoidance. It is:

> Safe and COLREGs-aware decision-making for one autonomous ownship operating in mixed maritime traffic with multiple independently controlled target vessels that may exhibit maneuver-mode shifts, delayed compliance, non-cooperative behavior, and unseen maneuvers.

The final system must implement:

1. One reinforcement-learning-controlled ownship.
2. Multiple independently controlled target vessels.
3. Fifteen discrete speed–yaw-rate maneuver actions.
4. Open-set maneuver-mode belief estimation.
5. Future maneuver-mode and trajectory propagation.
6. Candidate-action-conditioned short-horizon risk distributions.
7. A scalar navigation Q-network.
8. A separate safety-cost IQN.
9. Short-term and long-term safety gating.
10. COLREGs-aware lexicographic action selection.

The priority ordering is always:

```text
collision safety > COLREGs responsibility > navigation efficiency
```

Do not replace this ordering with a single weighted reward.

---

## 2. Source repository preservation

The original repository is a reproducible research baseline and must remain available.

Rules:

* Do not delete original training, evaluation, visualization, or environment code.
* Do not overwrite pretrained models.
* Do not remove or alter the original MIT license.
* Preserve the original repository citation in the README.
* Do not silently change existing baseline configuration semantics.
* Add adapters or new modules instead of rewriting unrelated legacy code.
* Maintain a configuration option that runs the original baseline behavior.
* Never use `git reset --hard`, `git clean -fd`, or destructive history rewriting.
* Do not discard uncommitted user changes.
* Do not push, publish, open a pull request, or upload artifacts unless explicitly requested.
* Do not download large datasets or checkpoints automatically.

New implementation code should preferably live under:

```text
acbr_siqn/
```

Legacy code may be changed only when a small compatibility modification is clearly preferable to duplication.

---

## 3. Required development workflow

Before modifying code:

1. Run `git status`.
2. Inspect the repository tree.
3. Read the README, configuration files, environment implementation, robot dynamics, IQN/DQN implementation, replay buffer, training loop, and evaluation scripts.
4. Identify the actual Python and dependency versions from the repository.
5. Reproduce or smoke-test the original baseline before changing its architecture.
6. Write an implementation map to:

```text
docs/implementation_plan.md
```

The implementation map must identify:

* reusable legacy modules;
* modules requiring adapters;
* modules requiring replacement;
* expected tensor shapes;
* environment API contracts;
* configuration migration;
* tests required for each phase.

Do not stop after writing a plan. After the baseline is understood, implement the requested phase and run its tests.

Work incrementally. A phase is complete only when:

* the code imports successfully;
* unit tests pass;
* a CPU smoke test passes;
* no NaN or infinite values occur;
* the repository remains runnable;
* changed behavior is documented.

When a non-blocking detail is unspecified, make a conservative engineering assumption, expose it through configuration, and record it in `docs/assumptions.md`.

Ask for clarification only when proceeding would risk data loss, invalidate the mathematical method, or require unavailable external assets.

---

## 4. Fixed algorithmic scope

The first paper implementation must not add unrelated methods.

Do not add:

* PPO or SAC as the main policy;
* continuous-action policy learning;
* FQF;
* diffusion trajectory prediction;
* large Transformers;
* graph neural networks unless strictly needed for an existing interface;
* control barrier function quadratic programming;
* multi-agent centralized training;
* communication or formation control;
* vision-language models;
* end-to-end thruster control;
* a second task-return IQN;
* an additional safety layer that duplicates existing safety gates.

External baselines may be implemented later under a separate baseline interface, but they must not alter the main ACBR-SIQN architecture.

---

## 5. Required package structure

Use the following target structure unless repository inspection reveals a stronger reason to adjust it:

```text
acbr_siqn/
├── belief/
│   ├── mode_definitions.py
│   ├── mode_filters.py
│   ├── open_set_filter.py
│   ├── duration_model.py
│   └── future_mode_predictor.py
│
├── environment/
│   ├── ego_vessel.py
│   ├── target_vessel.py
│   ├── target_behaviors.py
│   ├── scenario_generator.py
│   ├── observation_builder.py
│   └── acbr_env.py
│
├── risk/
│   ├── candidate_rollout.py
│   ├── target_sampler.py
│   ├── ship_domain.py
│   ├── short_term_risk.py
│   └── cvar.py
│
├── colregs/
│   ├── encounter_classifier.py
│   ├── responsibility.py
│   ├── phase_machine.py
│   └── rule_score.py
│
├── policy/
│   ├── target_set_encoder.py
│   ├── shared_encoder.py
│   ├── task_dueling_dqn.py
│   ├── safety_iqn.py
│   └── decision_gate.py
│
├── training/
│   ├── replay_buffer.py
│   ├── trainer.py
│   ├── curriculum.py
│   └── checkpointing.py
│
├── evaluation/
│   ├── metrics.py
│   ├── scenario_suite.py
│   ├── evaluator.py
│   └── calibration.py
│
└── utils/
    ├── config.py
    ├── seeding.py
    ├── logging.py
    └── validation.py
```

Keep public interfaces small and typed. Avoid circular imports.

---

## 6. Environment invariants

### 6.1 Controlled agents

Exactly one vessel is controlled by the learned ACBR-SIQN policy.

All other vessels are independently controlled by target behavior policies. They must not call the same reinforcement-learning policy as the ownship.

Target behaviors must support at least:

```text
CV
CA_POSITIVE
CA_NEGATIVE
CT_LEFT
CT_RIGHT
COLREGS_COMPLIANT
DELAYED_COMPLIANCE
NON_COOPERATIVE
SUDDEN_SWITCH
UNSEEN_TEST_BEHAVIOR
```

The kinematic belief modes and high-level behavior generators are different concepts. Do not treat `CV`, `CA`, and `CT` as direct labels for cooperation or COLREGs compliance.

### 6.2 Action space

The final ownship action space contains fifteen actions:

```text
3 longitudinal commands × 5 yaw-rate commands
```

Required longitudinal commands:

```text
decelerate
maintain
accelerate
```

Required yaw-rate commands:

```text
hard_port
soft_port
straight
soft_starboard
hard_starboard
```

The exact numeric values must be configuration parameters.

Add:

* command rate limits;
* minimum action hold duration;
* action-switch hysteresis;
* emergency interruption.

Do not hard-code action values inside network modules.

### 6.3 Dynamics

Initially retain the repository’s lightweight dynamics to enable fast training.

Provide interfaces for later additions:

* sway velocity;
* yaw inertia;
* actuator lag;
* current disturbance;
* parameter randomization.

Do not introduce a full MMG model before the lightweight implementation and tests are stable.

### 6.4 Observation API

Observations must separate:

* ownship state;
* goal-relative state;
* current disturbance;
* static-obstacle state;
* variable-length target-vessel state;
* target-vessel history;
* encounter information;
* maneuver belief summaries.

Do not flatten all target vessels into an undocumented vector inside the environment.

Use masks for padded targets and preserve permutation invariance in the target-set encoder.

---

## 7. Reward and safety-cost separation

The environment must expose conceptually separate outputs:

```text
navigation reward
actual one-step safety cost
termination information
diagnostic information
```

The navigation reward may contain only:

* goal progress;
* terminal goal reward;
* time cost;
* control-energy cost;
* action-smoothness cost.

The navigation reward must not contain:

* collision penalties;
* ship-domain intrusion penalties;
* CPA risk penalties;
* COLREGs penalties.

The actual one-step safety cost may contain:

* collision indicator;
* ship-domain intrusion;
* dangerous CPA cost.

COLREGs violations must be computed separately and used only for rule ranking after safety gating.

If compatibility with the original environment API is required, use an adapter and place safety cost in a typed transition or `info` field. Do not merge it back into the task reward.

---

## 8. Belief-model invariants

The maneuver-mode set is:

```text
CV
CA_POSITIVE
CA_NEGATIVE
CT_LEFT
CT_RIGHT
UNKNOWN
```

Each target-vessel belief must include:

```python
mode_probabilities
unknown_probability
switch_probability
mode_entropy
state_mean
state_covariance
mode_duration
```

Requirements:

* Mode probabilities must be non-negative.
* Mode probabilities must sum to one within numerical tolerance.
* Nominal modes use explicit Gaussian innovation likelihoods.
* The unknown mode uses an explicit heavy-tailed Student-t innovation likelihood.
* The unknown mode must not be represented only by random future sampling.
* Mode duration must influence the base transition matrix.
* Switch probability must be derived from probabilistic mode transitions, not an arbitrary sigmoid score.
* Belief filtering and COLREGs compliance estimation must remain separate.
* Belief calculations must be numerically stable in log space where appropriate.
* Covariance matrices must remain symmetric and positive semi-definite within tolerance.

Use a lightweight IMM/UKF/EKF-style implementation unless tests demonstrate a need for a more expensive particle filter.

Do not introduce Rao–Blackwellized particle filtering by default.

---

## 9. Future-mode prediction invariants

Future prediction must propagate mode sequences over the prediction horizon.

Do not freeze the current mode for the entire horizon.

The base model must support:

```text
P(z[k+1] | z[k], mode_duration)
```

The action-conditioned extension must support:

```text
P(z[k+1] | z[k], mode_duration, candidate-ownship-encounter-features)
```

Use:

```text
base transition logits + bounded residual network
```

The residual network must be small and regularized toward the base transition matrix.

Required candidate-action features include:

* predicted DCPA;
* predicted TCPA;
* relative bearing;
* encounter type;
* responsibility;
* encounter phase;
* ownship speed command;
* ownship yaw-rate command.

The implementation must include a configuration switch:

```text
action_conditioned_transition: true | false
```

When disabled, all candidate actions must use the same base target-mode transition model.

Do not claim or simulate human behavioral causality beyond what is encoded in the target behavior generator and available training data.

---

## 10. Candidate-action risk invariants

For every one of the fifteen candidate actions:

1. Roll out the ownship trajectory.
2. Sample future target-vessel mode sequences.
3. Sample future target-vessel trajectories.
4. Evaluate asymmetric ship-domain intrusion.
5. Evaluate hull collision.
6. Aggregate multi-vessel risk.
7. Construct a short-horizon empirical cost distribution.
8. Compute upper-tail CVaR.
9. Compute predicted collision probability.

Different candidate actions must use common random numbers where possible to reduce Monte Carlo comparison variance.

The ship domain must support separate:

```text
fore
aft
port
starboard
```

radii.

Static-obstacle cost must equal zero outside its configured safety distance.

The short-horizon distribution is:

```text
G_H(s, a)
```

It must not be inserted as the one-step cost target of the safety IQN.

This is a strict invariant. Reusing an overlapping multi-step prediction window as a one-step Bellman cost would double-count future risk.

---

## 11. Neural-network invariants

The main learned policy contains:

```text
shared scene encoder
task Dueling Double DQN head
safety-cost IQN head
```

### 11.1 Task head

The task head estimates:

```text
Q_R(s, a)
```

It is scalar.

Do not implement a task-return IQN unless explicitly requested as an ablation.

### 11.2 Safety head

The safety head estimates:

```text
Z_C(s, a; tau)
```

where the return is cumulative actual safety cost.

The safety IQN must be trained from actual one-step safety costs.

For a cost distribution, high values are dangerous. Upper-tail CVaR evaluation must sample:

```text
tau ∈ [beta, 1]
```

Do not copy the original repository’s lower-tail return-risk sampling without reversing the quantile interval.

Add an explicit unit test that fails if upper-tail and lower-tail sampling are confused.

### 11.3 Target-set encoder

Use parameter sharing across target vessels and a masked permutation-invariant aggregation mechanism.

A lightweight attention pool is acceptable.

Attention is an implementation mechanism, not a claimed research contribution.

---

## 12. Replay-buffer contract

Each transition must contain at least:

```python
observation
action
navigation_reward
actual_safety_cost
next_observation
terminated
truncated
```

Optional diagnostics may include:

```python
belief_summary
encounter_phase
short_term_cvar
predicted_collision_probability
colregs_score
scenario_id
behavior_family
```

Do not use predicted short-horizon cumulative risk as `actual_safety_cost`.

Replay serialization must include a version field.

Loading an incompatible replay format must raise a clear error rather than silently reinterpret fields.

---

## 13. Dual-timescale safety gate

Compute the short-term safe set:

```text
A_H = {
    a:
    short_term_CVaR(a) <= epsilon_H
    and
    predicted_collision_probability(a) <= p_max
}
```

Compute the long-term safe set:

```text
A_L = {
    a:
    safety_IQN_upper_tail_CVaR(a) <= epsilon_L
}
```

The final safe set is:

```text
A_safe = A_H ∩ A_L
```

Do not add the two risks together.

Do not introduce an arbitrary weighting coefficient between short-term and long-term risk.

If `A_safe` is empty, select the action with the smallest maximum normalized safety violation.

---

## 14. COLREGs decision invariants

COLREGs processing must be separated into:

1. encounter classification;
2. ownship/target responsibility;
3. encounter phase;
4. target compliance estimate;
5. candidate-action rule score.

Required encounter phases:

```text
NO_RISK
RESPONSIBILITY_ESTABLISHED
NORMAL_MANEUVER
TARGET_NON_COMPLIANCE
EMERGENCY
```

Required canonical scenarios:

* head-on;
* starboard crossing;
* port crossing;
* overtaking;
* target-vessel delayed maneuver;
* target-vessel non-compliance.

Action selection order:

1. Build the safe set.
2. Find the lowest COLREGs violation score among safe actions.
3. Keep actions within the configured rule-score tolerance.
4. Select the action with the largest task Q-value.
5. In emergency mode, safety overrides normal COLREGs preference.

Do not encode all COLREGs behavior as reward shaping.

---

## 15. Configuration requirements

All meaningful experiment parameters must be configuration-driven.

Required configuration groups:

```text
environment
ownship
target_vessels
action_space
observation
belief
prediction
ship_domain
short_term_risk
task_network
safety_iqn
safety_gate
colregs
training
evaluation
logging
```

No unexplained numeric constants in algorithm modules.

Validate configurations at startup and fail fast with actionable error messages.

Every saved checkpoint must include:

* resolved configuration;
* random seed;
* git commit hash when available;
* model architecture version;
* replay-buffer version;
* normalization statistics;
* training step.

---

## 16. Testing requirements

Use `pytest` unless the repository has an established equivalent.

Required unit tests:

### Baseline

* Original environment imports.
* Original DQN/IQN model imports.
* Original configuration loads.
* A short original episode runs.

### Environment

* Exactly one learned ownship exists.
* Target vessels do not invoke the learned ownship policy.
* Action count equals fifteen.
* Seeded scenario generation is deterministic.
* Target behaviors obey acceleration and yaw-rate bounds.
* Navigation reward and safety cost are separate.

### Belief model

* Mode probabilities sum to one.
* Unknown-mode likelihood is finite.
* Student-t likelihood is heavier-tailed than nominal Gaussian likelihood for large residuals.
* Switch probability rises after a genuine scripted mode change.
* A single small observation outlier does not always trigger a mode switch.
* Duration-aware transitions reduce one-step mode flicker.
* Forecasting permits future mode changes.

### Risk

* Ship-domain cost is zero outside the domain.
* Collision cost is positive on hull overlap.
* Static-obstacle cost is zero outside the safety radius.
* Common-random-number runs are reproducible.
* More dangerous samples produce larger upper-tail CVaR.
* Candidate actions produce different risk rankings in asymmetric scenarios.

### Safety IQN

* Quantile tensor shapes are correct.
* Cost CVaR uses `tau` in `[beta, 1]`.
* Lower-tail and upper-tail tests return different expected orderings.
* Distributional loss is finite.
* One optimizer step runs on CPU.
* Predicted multi-step risk is never used as the one-step Bellman safety cost.

### Decision gate

* `A_safe` equals the intersection of short- and long-term safe sets.
* Unsafe actions cannot win because of high task Q-values.
* COLREGs ranking only occurs inside the safe set.
* Empty-safe-set behavior selects minimum normalized violation.
* Emergency mode can override normal rule preference.

### Integration

* A complete CPU episode runs.
* A small training smoke test performs environment collection, replay insertion, one task update, and one safety update.
* No NaN or infinite values occur.
* A checkpoint can be saved and reloaded.
* Evaluation metrics can be generated from a deterministic scenario suite.

---

## 17. Evaluation and scientific-integrity rules

Never fabricate or estimate experimental results.

Clearly distinguish:

* implemented;
* unit-tested;
* smoke-tested;
* trained;
* evaluated;
* not yet validated.

Every reported result must include:

* configuration;
* seed;
* number of episodes;
* mean;
* standard deviation or confidence interval;
* checkpoint identifier.

Required metric groups:

* belief calibration;
* maneuver-switch detection;
* trajectory prediction;
* candidate-action risk ranking;
* collision safety;
* navigation efficiency;
* COLREGs compliance;
* computation time.

The implementation must support behavior-family train/test splits. Do not randomly split trajectories generated by the same behavior mechanism and present that as unseen-behavior generalization.

Provide an oracle evaluation mode using true maneuver modes and true switch times. Oracle information must never be exposed during normal training or deployment evaluation.

---

## 18. Documentation requirements

Maintain:

```text
docs/architecture.md
docs/implementation_plan.md
docs/assumptions.md
docs/data_contracts.md
docs/training.md
docs/evaluation.md
docs/migration_from_baseline.md
```

The README must include:

* original-project attribution;
* new project objective;
* installation;
* original baseline command;
* new training command;
* smoke-test command;
* evaluation command;
* configuration examples;
* current implementation status;
* known limitations.

Do not state that the complete research method is validated until full experiments have actually been run.

---

## 19. Code-quality rules

* Follow the repository’s existing Python style where reasonable.
* Use type hints for new public interfaces.
* Add concise docstrings to public classes and functions.
* Prefer dataclasses or typed structures over anonymous tuples.
* Validate tensor shapes near module boundaries.
* Keep device handling explicit.
* Avoid hidden global state.
* Avoid broad exception swallowing.
* Use structured logging instead of scattered print statements.
* Ensure CPU execution works.
* Make GPU acceleration optional.
* Keep deterministic seeding centralized.
* Do not add a dependency when the standard library or current dependency set is sufficient.
* Explain any necessary new dependency in `docs/implementation_plan.md`.
* Optimize only after profiling.
* Preserve clarity over premature vectorization.

---

## 20. Phase order

Implement in this order.

### Phase 0 — Baseline audit and preservation

* Reproduce baseline imports and a short episode.
* Map the existing code.
* Add smoke tests.
* Record baseline commands.
* Do not alter the algorithm.

### Phase 1 — Single-ownship environment

* Convert the active learning setup to one controlled ownship.
* Add independent target-vessel behavior policies.
* Add fifteen actions.
* Separate navigation reward and actual safety cost.
* Preserve original baseline mode.

### Phase 2 — Task Q and safety IQN

* Refactor reusable encoders.
* Implement scalar Dueling Double DQN task head.
* Implement safety-cost IQN.
* Modify replay-buffer schema.
* Add upper-tail cost-CVaR tests.

### Phase 3 — Open-set maneuver belief

* Implement nominal mode filters.
* Implement duration-aware transitions.
* Implement Student-t unknown mode.
* Implement posterior, entropy, and switch probability.
* Add belief calibration tests.

### Phase 4 — Future prediction and short-term risk

* Propagate future mode sequences.
* Roll out all candidate ownship actions.
* Sample target trajectories.
* Implement asymmetric ship domain.
* Implement short-term CVaR and collision probability.

### Phase 5 — Safety and COLREGs integration

* Implement short-term safe set.
* Implement long-term safe set.
* Intersect the sets.
* Implement encounter classification and phase machine.
* Implement lexicographic action selection.
* Add emergency fallback.

### Phase 6 — Action-conditioned transition residual

* Add the lightweight residual mode-transition model.
* Keep an action-independent configuration baseline.
* Train only from explicitly generated or available interaction data.
* Add ablation switches and tests.

### Phase 7 — Training and evaluation

* Add curriculum configurations.
* Add canonical scenario suite.
* Add unseen behavior-family split.
* Add metrics and calibration analysis.
* Add checkpointing and reproducible experiment commands.

Do not start a later phase while the current phase’s acceptance tests fail.

---

## 21. Required completion report

After every Codex task, report:

1. Current phase and status.
2. Files created.
3. Files modified.
4. Important design decisions.
5. Commands executed.
6. Tests passed.
7. Tests not run and why.
8. Known limitations.
9. Exact next implementation step.

Do not provide only a narrative summary. Include concrete file paths and commands.
