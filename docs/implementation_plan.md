# ACBR-SIQN implementation plan

## Multi-target training gate (2026-07-26)

The current phase is a preservation-first TMI-IQN training-distribution repair,
not a change to the published TMI equations or network.  The frozen audit
checkpoint remains diagnostic-only.  The implementation map for this gate is:

| Concern | Reuse | Adapter or addition | Contract / test |
| --- | --- | --- | --- |
| Dynamics and actions | `TMIEnv`, 15-action `DiscreteManeuverSpace` | none | decision period is `integration_dt * integration_substeps`; all validation uses the real simulator |
| Random scenario families | `TrainingScenarioGenerator`, `SINGLE_MANEUVER` target behavior | add `secondary_after_primary` and `frequent_risk_ranking`, seeded mirror/timing/geometry metadata | same seed is identical; distinct seeds produce distinct signatures; each target uses a stable ID |
| Evaluation scenarios | `ScenarioDefinition`, `ScenarioEvaluator` | seeded materialization for the two formerly deterministic failure cases | every evaluation episode records its scenario seed and realized geometry |
| Observation | `ObservationBuilder` distance sorting and `SceneVectorizer` padding | diagnostic slot/ID/mask/COLREGs extraction plus opt-in shared target encoder | raw state remains 162 floats: 14 fixed + 5x4 static + 8x16 target; target rows use shared phi and masked sum in architecture v3; no TMI terms enter state |
| Risk | unchanged `TMIRiskTracker` | per-target trace and risk-switch diagnostics | `R=max_i R_i`; EMA remains keyed by target ID across slot reorderings |
| Scenario admission | existing simulator rollouts | hold-course/direct-to-goal danger checks, finite-depth action-sequence search, physical response-window estimate | raw danger >= 0.90, solvable >= 0.85, clearly unsolvable <= 0.05, invalid geometry <= 0.05 |
| Response time | existing evaluation trace | persistent first-action response plus auxiliary sustained safety-improvement response | trigger, pre-event stable action, first/effective response steps and times; no-trigger is explicitly missing |
| Training distribution | existing method-independent sampler and manifest | seven configured families with weights 0.15/0.20/0.15/0.15/0.15/0.10/0.10 | the three gate methods consume the same manifest, seed stream, state, reward, network scale and action grid |
| Diagnostics | frozen checkpoint loader | JSONL per-step target/risk/action traces and stratified summaries | no replay insertion, optimizer update, epsilon schedule or global-step advance |
| CPU | existing benchmark | thread matrix 1/2/4/half physical cores and evaluation-worker matrix 1/2/4 | record environment/update/evaluation throughput, inference/risk latency, CPU and memory |

The new code remains under `tmi_iqn/`, `configs/`, `tests/`, and standalone
gate entry points.  The legacy baseline and the separate `acbr_siqn/` research
implementation are not rewritten.  Formal 500k training is outside this phase
and is prohibited until every gate criterion has measured evidence.

> 2026-07-25 scope note: the user-requested TMI-IQN paper implementation is a
> separate method and takes precedence over the earlier ACBR-SIQN roadmap for
> this branch. Its repository audit, tensor contracts, formula mapping,
> configuration migration and tests are recorded in
> `docs/TMI_IQN_AUDIT.md` and `docs/TMI_IQN_IMPLEMENTATION.md`. Existing ACBR
> modules are preserved and used only where their environment contracts do not
> alter TMI semantics.

## Audit snapshot

Audit date: 2026-07-21. The repository was inspected before new algorithm code was
added. The pre-existing user change in `scripts/plot_eval_returns.py` and the
untracked files reported by `git status` were left untouched.

The legacy implementation is a decentralized multi-robot navigation baseline:

| Concern | Legacy implementation | Audit result |
| --- | --- | --- |
| Environment | `marinenav_env/envs/marinenav_env.py` | `MarineNavEnv2` advances every robot from a list of actions and returns per-robot observations, rewards, dones, and infos. |
| Dynamics | `marinenav_env/envs/utils/robot.py` | Lightweight surge speed plus yaw-rate model, 0.05 s integration and 10 substeps per decision. |
| Observation | `Robot.perception_output` | 39 scalars: self 4, five static objects x 3 = 15, five dynamic objects x 4 = 20. |
| Action | `Robot.compute_actions` | 9 actions: acceleration `[-0.4, 0.0, 0.4]` x yaw rate `[-pi/6, 0, pi/6]`. |
| Reward | `MarineNavEnv2.step` | `-1` time, distance progress, `-50` collision, `+100` goal; safety and task terms are mixed. |
| DQN | `policy/DQN_model.py` | Three observation encoders followed by two hidden layers; output shape `(batch, 9)`. |
| IQN | `policy/IQN_model.py` | Output shape `(batch, num_tau, 9)`; default `num_tau=8`. Samples `tau = U(0,1) * cvar`, hence lower-return-tail sampling when `cvar < 1`. |
| CVaR direction | `IQN_Policy.calc_cos`, `Agent.adjust_cvar` | Smaller `cvar` samples lower return quantiles. This must not be copied unchanged to a future upper-tail safety-cost IQN. |
| Replay | `policy/replay_buffer.py` | Anonymous 5-tuples `(state, action, reward, next_state, done)` with no schema version. |
| Training | `policy/trainer.py`, `train_rl_agents.py` | A shared cooperative agent is called for every cooperative robot. Training config is expanded as a Cartesian product; schedules are passed to the environment. |
| Evaluation | `run_experiments.py`, `policy/trainer.py` | Compares adaptive IQN, IQN, DQN, APF, and RVO. Evaluation artifacts are JSON/NPZ plus figures. |
| Visualization | `env_visualizer.py`, `scripts/visualize_*.py`, `scripts/plot_eval_returns.py` | Replays saved trajectories and optionally plots return distributions/Q values. Some scripts contain user-specific placeholder paths. |
| Checkpoint | DQN/IQN `save` methods | DQN: `dqn_network_params.pth` + `dqn_constructor_params.json`; IQN: `network_params.pth` + `constructor_params.json`. No optimizer, replay, normalization, or resolved training config is embedded. |
| Config loading | `train_rl_agents.py` | `json.load`, then `training_schedule` and `eval_schedule` are removed before trial expansion. DQN default `save_dir` is an absolute Linux path; IQN uses a relative path. |

The declared legacy platform is Ubuntu 20.04 with Gym 0.19.0. The actual CPU
smoke test used Windows, Python 3.10.1, NumPy 1.26.4, SciPy 1.13.0,
PyTorch 1.12.0+cpu, and Gym 0.26.2. Direct class use remains compatible; the
legacy environment does not implement Gym 0.26's reset/step signature.

## Baseline verification

The following were executed successfully on CPU:

- both legacy training JSON files loaded;
- `MarineNavEnv2(seed=7).reset()` produced six 39-dimensional observations;
- five environment steps ran with action 4 for every robot;
- fresh DQN produced `(2, 9)` and fresh IQN produced `(2, 8, 9)` with taus
  `(2, 8, 1)`;
- supplied DQN and IQN checkpoints loaded and each completed one finite forward
  pass.

The environment method `get_action_space_dimension()` refers to nonexistent
`self.robot`; it is not used by the verified entry points and is documented as a
legacy defect rather than changed during baseline preservation.

## Module disposition

### Reuse without semantic changes

- Legacy `Robot` dynamics are the numerical reference for the initial
  lightweight ownship dynamics.
- Legacy DQN/IQN classes and pretrained checkpoints remain available for
  baseline smoke tests.
- `MarineNavEnv2.episode_data()` remains the legacy evaluation serialization
  source.
- APF/RVO and visualization code remain available as original baselines.

### Adapt behind new interfaces

- The surge/yaw-rate integration is represented by `EgoVessel` and
  `TargetVessel`; this avoids changing legacy multi-agent semantics.
- Environment configuration is loaded through a validated ACBR JSON loader.
- Phase 1 observations remain structured instead of flattening target vessels.

### Replace for ACBR-SIQN phases

- Shared-policy multi-robot control is replaced by exactly one learned ownship
  plus independently instantiated target policies.
- The 9-action legacy grid is replaced only in ACBR mode by a configured 15-action
  grid.
- Mixed legacy reward is replaced by separate navigation reward, actual one-step
  safety cost, and COLREGs diagnostic score.
- In Phase 2, the anonymous replay tuple is replaced by a named, versioned ACBR
  transition. The legacy return IQN is not reused: a scalar task DQN and a
  separate upper-tail safety-cost IQN are implemented behind new interfaces.
  Legacy implementations remain intact.

## Environment contracts and shapes

Phase 1 returns a typed `StepResult`:

```text
observation: SceneObservation
navigation_reward: scalar float
actual_safety_cost: scalar non-negative float
terminated: bool
truncated: bool
info: StepDiagnostics
```

`SceneObservation` has separate ownship, goal-relative, current, static-obstacle,
target, target-history, encounter, and belief-summary fields. Each visible target
uses relative position (2), relative velocity (2), distance (1), bearing (1),
heading difference (1), and speed (1). Target arrays are variable length in the
environment. `SceneTensorizer` pads them for Phase 2 and emits a boolean mask
consumed by the target-set encoder.

Implemented Phase 2 neural boundaries:

```text
ownship/goal/current/static features -> fixed-size tensors
targets -> (batch, max_targets, target_feature_dim)
target mask -> (batch, max_targets), bool
shared scene embedding -> (batch, scene_feature_dim)
task Q -> (batch, 15)
safety IQN -> (batch, num_tau, 15)
```

The task and safety heads consume the same `SharedSceneEncoder` instance. The
target pool is permutation-invariant and ignores padding. Task output is scalar
per action; only the safety-cost head is distributional.

## Phase 2 Bellman and risk semantics

- Task update: `navigation_reward` with online task action selection and target
  task evaluation (Double DQN).
- Safety update: environment `actual_safety_cost` only, with full-distribution
  quantile training and a frozen target safety head.
- Upper-tail risk evaluation: sample
  `tau = beta + (1 - beta) * U(0,1)` and average predicted costs. Larger values
  mean more danger.
- Predicted short-horizon risk may exist only as replay diagnostics at this
  phase; it is not a one-step Bellman cost.
- Replay format version `1` and checkpoint format version `1` reject
  incompatible serialized data explicitly.

## Phase 3 belief semantics

For every visible target, `MultiTargetBeliefTracker` owns one
`OpenSetManeuverFilter`. The filter consumes only the observable target-history
state `(x, y, heading, speed, vx, vy)` and exposes:

```text
P(CV), P(CA_POSITIVE), P(CA_NEGATIVE), P(CT_LEFT), P(CT_RIGHT), P(UNKNOWN)
unknown probability
probabilistic switch probability
mode entropy
mixture state mean and PSD covariance
dominant-mode duration
```

Nominal innovations use explicit Gaussian log likelihoods. UNKNOWN uses an
explicit multivariate Student-t log likelihood with configured degrees of
freedom. The base transition matrix is row-stochastic and increases diagonal
persistence with mode duration. Switch probability is the normalized joint
posterior mass where previous and current modes differ. Scripted behavior names
are diagnostic-only and never enter the filter.

Phase 3 itself leaves `action_conditioned_transition`, future-mode propagation,
candidate rollouts, and the safety gate disabled.

## Phase 4 future prediction and short-term risk semantics

- `FutureModePredictor` samples complete duration-aware mode sequences; it does
  not freeze the current mode over the horizon.
- `TargetTrajectorySampler` samples belief-state uncertainty and bounded
  mode-conditioned dynamics. Initial mode, transitions, initial state, and
  process noise are generated once and reused for all actions.
- `CandidateOwnshipRollout` advances all fifteen configured maneuver commands
  with the lightweight dynamics and configured command-rate limits.
- `AsymmetricShipDomain` uses independent fore, aft, port, and starboard radii.
  Hull overlap and static-obstacle proximity are separate positive costs and
  are exactly zero outside their configured boundaries.
- `ShortTermRiskEvaluator` constructs empirical `G_H(s,a)`, upper-tail cost
  CVaR, and predicted collision probability for every candidate. Multi-vessel
  cost aggregation is configuration-selected.
- `G_H(s,a)` remains diagnostic and is never substituted for replay
  `actual_safety_cost`.
- Action-conditioned target transitions and the Phase 5 decision gate remain
  disabled in the Phase 4 configuration.

## Phase 5 safety and COLREGs decision semantics

- `DualTimescaleDecisionGate` constructs the short-term set from independent
  CVaR and collision-probability limits, constructs the long-term set from the
  safety-IQN upper-tail CVaR limit, and uses their exact intersection. It never
  sums the two timescales.
- When the intersection is empty, the fallback minimizes the maximum of the
  three normalized violations. Task Q is only a deterministic tie-breaker.
- Encounter classification, ownship responsibility, target-compliance
  estimation, encounter phase, and candidate rule scoring remain separate
  interfaces. Observed compliance uses target heading history to advance the
  phase machine. F29 candidate compliance is then computed from candidate
  ownship and sampled target futures and used only for candidate rule ranking.
- Normal selection first keeps the minimum-rule-score band inside the safe set
  and then maximizes scalar task Q. Emergency selection ignores the normal rule
  preference and minimizes normalized safety risk.
- COLREGs scores are decision diagnostics only: they are not added to navigation
  reward or actual safety cost. Their geometry and score scales are
  configuration-driven.
- C09 instruments belief output, future-mode samples, target trajectory samples,
  short-term risk, safety-IQN risk, COLREGs score, and task Q at controlled
  decision boundaries. Every intervention must change its downstream signal
  and the final selected action for the dependency to count as active.
- Phase 5 continues to use the action-independent future-mode transition model.
  The bounded action-conditioned residual remains Phase 6 work.

## Phase 6 action-conditioned transition semantics

- `CandidateEncounterFeatureBuilder` derives candidate DCPA, TCPA, relative
  bearing, encounter type, responsibility, phase, longitudinal/speed command,
  and yaw-rate command from observable state and each ownship rollout.
- `ActionConditionedTransitionResidual` computes a small MLP residual, bounds
  every logit with configured `bound * tanh`, and adds it to the log of the
  duration-aware base transition before a row softmax.
- The residual output layer is zero-initialized. A fresh Phase 6 model therefore
  recovers the base transition, while trained parameters can distinguish
  candidate actions without removing duration dependence.
- The disabled switch bypasses the residual entirely. Tests exercise both
  enabled and action-independent paths.
- Common initial-mode uniforms, transition uniforms, initial-state normals, and
  process normals are reused across candidates. Conditioned probabilities may
  map the same transition uniform to different modes.
- Supervised loss requires explicit source/next mode labels and includes
  KL-to-base plus residual-L2 terms. No hidden behavior-family label is read and
  no automatic training data is fabricated.
- Phase 7 curriculum, scenario suites, metrics, and full experiment workflows
  remain outside Phase 6.

## Phase 7 training and evaluation semantics

- `CurriculumSchedule` selects deterministic, configuration-defined target
  counts, behavior mechanisms, and spawn jitter from collected environment
  step. It deep-copies rather than mutating the base configuration.
- `Phase7TrainingRunner` collects transitions through the final safety/COLREGs
  gate. Exploration is restricted to rule-eligible safe candidates and never
  bypasses the empty-safe-set fallback.
- Replay updates retain the Phase 2 invariant: task learning uses navigation
  reward and safety IQN learning uses only actual environment one-step cost.
- Phase 7 checkpoints add the Phase 6 residual state to the already versioned
  policy/target/optimizer metadata and expose a SHA-256 checkpoint identifier.
  Replay, curriculum position, full in-progress environment/observation/phase
  state, and runner/trainer/global RNG states resume exactly with a resolved-
  config check; partial episodes are not discarded.
- `ModeTransitionDatasetCollector` produces versioned explicit source/next
  kinematic-mode labels from train-partition simulator interactions. Normal
  observations drive decisions; oracle state is label-only and behavior-family
  identity is absent from the residual feature vector.
- `ActionConditionedResidualTrainer` performs the separately authorized
  supervised residual update and serializes dataset provenance, optimizer/RNG
  state, resolved config, and a content-derived artifact identifier.
- Relative config inheritance provides a fully resolved smoke config and a
  research-scale template without duplicating the canonical suite.
- The Phase 7 target tensor can append eleven ID-aligned belief features to the
  eight observable kinematic features. Both learned heads consume the same
  belief-aware scene embedding; the no-belief ablation has a distinct model and
  observation-feature checkpoint version.
- `Phase7ExperimentRunner` consumes the configured environment-step budget
  exactly, performs configured warm-up/updates, checkpoints and RNG-isolated
  normal evaluations, and writes resolved config, JSONL events and a manifest.
- `CanonicalScenarioSuite` parses head-on, both crossing directions,
  overtaking, delayed maneuver, non-compliance, and unseen maneuver definitions
  from config. Train/validation/unseen partitions are disjoint behavior
  mechanisms, not trajectory samples.
- Normal evaluation cannot access oracle state. Explicit oracle evaluation
  substitutes one-hot true modes, switch events, and duration only in the
  evaluator prediction belief; no oracle fields enter observation or replay.
- Reports cover every required metric group and contain resolved config, seeds,
  episodes, checkpoint id, mean, sample standard deviation, and 95% confidence
  interval. Missing oracle/counterfactual metrics are omitted, never invented.

## Phase acceptance map

| Phase | Implementation | Required tests |
| --- | --- | --- |
| 0 | Baseline config, imports, rollout, model forward, seeding/logging utilities | `test_legacy_baseline.py` and smoke script |
| 1 | Single ownship, independent target behaviors, 15 actions and command constraints, separated signals | `test_single_ego_env.py`, `test_action_space.py`, `test_reward_cost_separation.py`, `test_target_behaviors.py` and Phase 1 smoke script |
| 2 | Shared encoder, scalar dueling task DQN, upper-tail safety-cost IQN, versioned replay | Safety IQN tensor/loss/CVaR, replay contract, CPU optimizer smoke, checkpoint tests |
| 3 | Duration-aware open-set maneuver belief with Student-t UNKNOWN | Posterior normalization, heavy tails, switch/duration scenarios, calibration tests |
| 4 | Future mode sequences, target sampling, asymmetric domain, common-random-number candidate risk | Future switching, geometry, reproducibility, upper-tail short-risk ranking |
| 5 | Dual safety-set intersection and COLREGs lexicographic gate | Safe-set, fallback, encounter/phase, emergency and rule ranking tests |
| 6 | Bounded action-conditioned transition residual | On/off ablation, residual bound and KL regularization tests |
| 7 | Belief-aware shared encoder, curriculum, deterministic suite, explicit transition data/trainer, exact-budget orchestration, resumable state, metrics, oracle-only evaluation | Q/IQN belief consumption, permutation/ID alignment, checkpoint schema, budget/resume/RNG isolation, training/checkpoint/evaluation integration, inheritance, and leakage tests |

## Commands

From the repository root on Windows:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_baseline.py
.\.venv\Scripts\python.exe scripts\smoke_phase1.py --config config\acbr_siqn\phase1_single_ego.json
.\.venv\Scripts\python.exe scripts\smoke_phase2.py --config config\acbr_siqn\phase2_safety_iqn.json
.\.venv\Scripts\python.exe scripts\smoke_phase3.py --config config\acbr_siqn\phase3_open_set_belief.json --steps 20
.\.venv\Scripts\python.exe scripts\smoke_phase4.py --config config\acbr_siqn\phase4_short_term_risk.json
.\.venv\Scripts\python.exe scripts\smoke_phase5.py --config config\acbr_siqn\phase5_safety_colregs.json
.\.venv\Scripts\python.exe scripts\smoke_phase6.py --config config\acbr_siqn\phase6_action_conditioned.json
.\.venv\Scripts\python.exe scripts\smoke_phase7.py --config config\acbr_siqn\phase7_training_evaluation.json
.\.venv\Scripts\python.exe scripts\smoke_phase7_transition_data.py --config config\acbr_siqn\phase7_training_evaluation.json
.\.venv\Scripts\python.exe scripts\smoke_phase7_experiment.py --config config\acbr_siqn\phase7_experiment_smoke.json
.\.venv\Scripts\python.exe -m pytest tests -q
```

Bounded Phase 7 training/evaluation commands are documented in `docs/training.md`
and `docs/evaluation.md`. No full training or scientific experiment was run.

## Phase 0-7 completion status

- **Implemented:** Phase 0 preservation utilities/configuration/documentation and
  the Phase 1 environment boundary; Phase 2 shared encoder, scalar dueling task
  Double DQN, safety-cost IQN, replay/trainer, and checkpoint boundary; Phase 3
  Gaussian nominal filters, Student-t UNKNOWN, duration-aware transitions,
  posterior summaries, switch inference, and environment integration; Phase 4
  future mode/trajectory sampling, 15-action rollout, asymmetric geometry,
  common-random-number risk distributions, CVaR, and collision probability;
  Phase 5 dual-timescale safety intersection, minimum-normalized-violation
  fallback, encounter classification, responsibility, compliance/phase state,
  COLREGs rule ranking, and emergency override; Phase 6 candidate feature
  construction, bounded transition residual, base-model ablation, regularized
  explicit-label loss, and conditioned CRN integration; Phase 7 curriculum,
  mechanism splits, canonical suite, gated collection/update, auxiliary
  checkpoint roundtrip, exact mid-episode replay/curriculum/RNG resume,
  belief-aware shared Q/IQN inputs, exact-budget automatic orchestration,
  versioned explicit
  transition labels, a separated residual optimizer/artifact, inherited
  experiment configs, normal/oracle isolation, metrics, and report output.
- **Unit-tested:** 103 Phase 0-7 tests passed on CPU. The suite covers task and safety
  shapes, masked permutation invariance, exact upper-tail sampling, lower/upper
  regression, finite quantile loss, replay-version enforcement, reward/cost
  separation, CPU optimizer updates, checkpoint compatibility, posterior
  normalization, heavy-tail regression, PSD covariance, duration persistence,
  switch scenarios, small-outlier robustness, deterministic calibration, future
  switching, asymmetric geometry, CRN reproducibility, candidate risk ranking,
  `G_H`/Bellman separation, exact safe-set intersection, unsafe-task-Q
  exclusion, empty-set fallback, canonical encounter geometry, delayed and
  non-compliant target phases, lexicographic rule ranking, and emergency
  override, required candidate features, zero-residual base recovery, residual
  bounds, row stochasticity, enabled/disabled ablation behavior, finite
  supervised optimizer update, conditioned CRN reproducibility, deterministic
  curriculum resolution, canonical scenarios, unseen-family isolation, oracle
  leakage prevention, metric summaries, full configured episodes, extended
  checkpoint reload, belief-to-both-head input flow, belief ID alignment and
  no-belief schema incompatibility, exact mid-episode resume, budget stopping,
  evaluation RNG isolation, and end-to-end Phase 7 CPU integration.
- **Smoke-tested:** `smoke_baseline.py`, `smoke_phase1.py`, `smoke_phase2.py`,
  `smoke_phase3.py`, `smoke_phase4.py`, `smoke_phase5.py`, `smoke_phase6.py`,
  `smoke_phase7.py`, and `smoke_phase7_transition_data.py` exited 0. Phase 2
  used seed `23`, collected 16 transitions, and completed one task and one
  safety optimizer update on CPU. Phase 3 used seed `31` and ran 20
  belief-update steps. Phase 4 used seed `43`, 12 prediction steps, and 32
  samples for each of 15 actions.
  Phase 5 used seed `53` and executed one complete CPU gated decision plus one
  environment step for all 15 candidates. Phase 6 used seed `61`, evaluated all
  15 candidates through the conditioned transition path, checked the disabled
  ablation, and executed one gated CPU environment step. Phase 7 used seed `71`,
  collected one four-transition replay batch, ran one task and one safety
  update, round-tripped an extended checkpoint, and completed a four-step
  deterministic evaluation episode. The transition-data smoke collected four
  explicit train-partition labels, round-tripped dataset version 2 and
  residual-artifact version 1,
  completed one finite residual update, injected it into the main runner, ran
  one task/safety update batch, and resumed the combined checkpoint on CPU.
  The automatic experiment smoke stopped at step 3, restored the same partial
  episode, reached exactly 8/8 configured steps, performed periodic normal
  evaluations, and emitted checkpoint/event/manifest artifacts.
- **Fully trained:** no; only bounded smoke updates were run.
- **Evaluated:** implementation-level normal/oracle smoke episodes ran; no
  scientific evaluation was run.
- **Not yet validated:** learned safety performance, dataset-level belief
  calibration/generalization, predictive-risk calibration, COLREGs policy
  performance, trained action-conditioned prediction improvement, full-scale
  curriculum convergence, unseen-family generalization, and calibrated
  scientific results.

The passing legacy tests emitted 17,948 `PendingDeprecationWarning` messages from
the original use of `numpy.matrix`. They were retained as visible audit evidence
and were not suppressed by changing the legacy numerical code.

## Current handoff: profiling gate before Phase B

The current task is in the performance-profiling gate between Pilot A admission
and a small Phase B training loop. `scripts/profile_phase_b.py` provides
observational timing wrappers around the production decision and learner update
boundaries. It does not change formal configuration or random behavior. Bounded
evidence is stored under `artifacts/performance_profiling/`; the full Pilot
configuration profiling run was not completed, so Phase B remains blocked.
