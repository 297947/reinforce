# Data contracts through Phase 7

## Phase 1 observation

`SceneObservation` keeps the following fields separate:

- ownship state `(x, y, heading, speed, vx, vy)`;
- goal-relative body-frame `(x, y, distance, bearing)`;
- body-frame current disturbance `(vx, vy)`;
- variable-length static obstacle tuples `(x, y, radius)`;
- variable-length `TargetObservation` values;
- finite per-target histories;
- geometric encounter diagnostics;
- a typed belief-summary collection when Phase 3 is enabled.

Scripted target behavior names are absent from target observations. They appear
only in step diagnostics so tests and later oracle evaluation can inspect the
generator without leaking it to a normal policy.

## Phase 1 transition

`StepResult` contains:

```text
observation
navigation_reward
actual_safety_cost
terminated
truncated
info
```

`info.navigation` contains only goal progress/completion, time, energy, and
smoothness. `info.safety` contains only collision, ship-domain intrusion, and
dangerous CPA. `info.colregs_violation_score` is outside both totals.
The F18 smoothness severity is the squared Euclidean change in normalized
physical commands:

```text
(Delta longitudinal / maximum longitudinal)^2
+ (Delta yaw rate / maximum yaw rate)^2
```

The `actual_safety_cost` is evaluated after the executed ownship and independent
target updates.  It uses the F11 asymmetric normalized domain distance and the
F19 squared domain/CPA terms.  Prediction horizon, trajectory-sample count,
and short-term CVaR confidence do not enter this value.  Replay stores this
realized scalar directly under `actual_safety_cost`; predicted `G_H` and CVaR
remain optional diagnostics only.

## Learned tensor batch

`SceneTensorizer` converts structured observations into:

```text
fixed:       (batch, fixed_feature_dim), float32
targets:     (batch, max_targets, 8 or 19), float32
target_mask: (batch, max_targets), bool
```

The fixed vector contains ownship, goal-relative, current, and configured
static-obstacle slots. The no-belief baseline retains eight observable target
features. With `observation.learned_belief_features.enabled: true`, eleven
label-free belief values are appended after matching by `target_id`:

```text
P(CV), P(CA+), P(CA-), P(CT_LEFT), P(CT_RIGHT), P(UNKNOWN)
switch probability, normalized entropy, normalized duration
log-scaled position covariance trace, log-scaled velocity covariance trace
```

Missing or duplicate per-target beliefs fail at tensorization. Target padding
is zero-filled and excluded by `target_mask`; masked set pooling remains
permutation invariant. Feature schema 1/target dimension 8 is the no-belief
architecture; feature schema 2/target dimension 19 is the belief-aware
architecture. Checkpoint loading rejects cross-schema reinterpretation.

## Phase 2 replay transition

`Transition` is a named, versioned contract:

```text
observation
action
navigation_reward
actual_safety_cost
next_observation
terminated
truncated
diagnostics                 # optional, never a Bellman signal
safety_cost_source          # must be "environment_actual"
```

The replay buffer format version is `1`. Loading another version fails
explicitly. A predicted short-horizon risk may be retained in `diagnostics`,
but the trainer reads the environment's `actual_safety_cost` field for the
safety Bellman target and never substitutes the diagnostic value.

## Phase 3 maneuver belief

Every visible target has one `ManeuverBelief`:

```text
target_id
mode_probabilities          # CV, CA_POSITIVE, CA_NEGATIVE,
                            # CT_LEFT, CT_RIGHT, UNKNOWN
unknown_probability
switch_probability
mode_entropy
state_mean                  # world-frame (x, y, vx, vy)
state_covariance            # symmetric PSD 4 x 4 matrix
mode_duration               # dominant-mode expected duration, rounded to steps
```

Probabilities are finite, non-negative, and sum to one. Switch probability is
computed from the normalized joint posterior over previous and current modes.
No scripted target behavior family is present in this contract. With
`belief.enabled: false`, `SceneObservation.belief_summaries` remains empty.

## Phase 4 short-horizon risk

Each candidate produces a `ShortTermRiskEstimate`:

```text
action_index
cost_samples                         # empirical G_H(s,a)
upper_tail_cvar                       # mean upper (1-beta) cost mass
predicted_collision_probability       # any hull/static collision in horizon
```

All fifteen estimates in one evaluation share the same sampled target modes,
initial states, and process noise. `cost_samples` are optional replay
diagnostics only; the replay field `actual_safety_cost` remains the environment
one-step cost.

## Phase 5 decision

`DecisionGateResult` records:

```text
selected_action
short_term_safe_actions
long_term_safe_actions
safe_actions                         # exact intersection
rule_eligible_actions
used_empty_safe_set_fallback
emergency_override
maximum_normalized_violation         # per-action max, never a risk sum
```

`Phase5Decision` additionally preserves short-term estimates, long-term safety
CVaR, scalar task Q values, COLREGs scores, rule contexts, and emergency state.
Encounter classification, responsibility, target compliance, phase, and rule
score remain distinct typed concepts.

Each `ShortTermRiskEstimate` also carries zero or more typed
`CandidateComplianceEstimate(target_id, probability)` records. Phase 5 provides
one record per visible target for every candidate. `candidate_rule_contexts`
has shape `[15][visible_target_count]` and copies those probabilities into the
action-specific rule contexts; `rule_contexts` remains the observed/current
phase diagnostic for compatibility.

## Phase 6 action-conditioned transition

Each candidate/target feature record contains:

```text
target_id
predicted_dcpa
predicted_tcpa
relative_bearing
encounter_type
responsibility
encounter_phase
ownship_speed_command
ownship_yaw_rate_command
```

`ownship_speed_command` is the configured longitudinal maneuver command, not an
absolute target-speed setpoint. Continuous values are normalized with explicit
configuration scales. Encounter type, responsibility, and phase are one-hot
encoded, producing a 19-element feature vector.

The residual network boundary is:

```text
features:            (batch, 19)
base probabilities:  (batch, 6, 6) or (6, 6)
residual logits:      (batch, 6, 6), bounded
conditioned P:        (batch, 6, 6), row stochastic
source/next labels:   (batch,), explicit supervised data only
```

Common random number tensors retain their Phase 4 shapes and are reused for
each candidate. Candidate-specific transition probabilities consume the same
uniform values instead of reusing one already-sampled target trajectory.

## Phase 7 curriculum and evaluation

Each curriculum stage contains a unique name, start environment step, target
count, allowed behavior families, and spawn jitter. Resolving a stage returns a
deep-copied configuration and never mutates the source experiment config.

Canonical scenario definitions contain scenario id, encounter label, ownship
overrides, target mechanisms, static obstacles, current, episode limit, seed
offset, and a mechanism-level partition. Partitions are exactly `train`,
`validation`, or `test_unseen` and must be disjoint.

`EpisodeMetrics` records collision safety, navigation, COLREGs, computation,
candidate-risk selection, trajectory error, and optional oracle-only belief and
switch metrics. `EvaluationReport` contains:

```text
checkpoint_id                     # SHA-256 content identifier
resolved_config
seeds
episode_count
oracle
summaries[name]                   # count, mean, sample std, 95% CI
episodes[]                        # actual per-episode records
```

Oracle target mode, switch event/time, and duration exist only inside the
gated evaluator. They are converted to a one-hot `ManeuverBelief` for oracle
prediction and are never added to the normal observation or replay schema.

## Phase 7 explicit mode-transition dataset

`ModeTransitionDataset` format version `2` contains only explicit simulator
kinematic-command labels. Each `ModeTransitionRecord` stores:

```text
scenario_id, partition, seed, episode_index, environment_step
target_id, requested_action_index, action_index    # action_index is executed
applied_longitudinal_command, applied_yaw_rate_command
candidate_features                    # the 19 observable Phase 6 inputs
source_mode, next_mode, source_duration
```

The collector first executes the gated request through hold, hysteresis,
rate-limit, and emergency logic. It then rebuilds the one-step supervision
feature from the pre-transition observation using the selected action and
actually applied commands. Requested and executed actions are never silently
interchanged. Version 1 datasets are intentionally incompatible with this
contract and fail loading.

Collection is allowed only from scenarios whose behavior mechanism belongs to
the configured train partition. Generator behavior-family names enforce the
split but are absent from `candidate_features` and cannot enter the residual
network. The serialized root includes dataset version, label source, resolved
config, scenario ids, and seeds; incompatible versions fail explicitly.

Phase 7 checkpoints optionally include training-state version `2`: replay
contents and replay RNG, collected environment-step/curriculum position,
runner/trainer RNGs, Python/NumPy/Torch RNGs, the complete in-progress
`ACBREnv`, current structured observation, and encounter phase-machine state.
Resume requires the exact resolved configuration. A checkpoint taken during an
episode resumes that same next transition; no partial episode is discarded.

The automatic experiment directory contains `resolved_config.json`, JSONL
events, `manifest.json`, content-identified checkpoints, and periodic normal
evaluation reports. The manifest records requested/configured/actual
environment steps, optimizer steps, replay size, input/model versions, seed,
residual artifact provenance, and every checkpoint/evaluation path.
