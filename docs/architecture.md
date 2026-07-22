# Current architecture through Phase 7

The repository has two explicit execution paths.

```text
Legacy JSON -> MarineNavEnv2 -> shared cooperative Agent -> legacy DQN/IQN

ACBR Phase 1-5 JSON -> ACBREnv
                    |-- one EgoVessel <- one discrete learned-action request
                    |-- TargetVessel 0 <- independent behavior instance
                    |-- TargetVessel 1 <- independent behavior instance
                    `-- structured SceneObservation
                          /                \
             observable target history    SceneTensorizer
                       |                         |
            one open-set filter/target          |
                 /              \               |
     five Gaussian modes    Student-t UNKNOWN   |
                       |                        |
                ManeuverBelief -- ID-aligned target features
                                      |
                               SharedSceneEncoder
                                  /           \
                            task DQN        safety IQN
```

`ACBREnv` owns signal separation. Its transition contains a navigation-only
reward, actual one-step safety cost, and an independent COLREGs diagnostic. The
`CommandConstraintController` resolves requested actions before the ownship
dynamics receive them. Target policies never call the ownship policy.
Navigation action smoothness is computed from the squared normalized changes of
the actually applied longitudinal and yaw-rate commands, after command
constraints have been resolved.

The scene encoder is a single shared module used by both heads. Its target
branch applies one per-target encoder and masked, permutation-invariant pooling;
padding never contributes to the pooled representation. The task head estimates
scalar `Q_R(s,a)` values and uses Double DQN selection/evaluation. The safety
head estimates cumulative actual safety-cost quantiles `Z_C(s,a;tau)`.

The Phase 2 trainer stores separated signals in a versioned replay buffer. Task
targets consume only `navigation_reward`; safety targets consume only
`actual_safety_cost`. Bellman training samples the full quantile interval. Risk
evaluation samples `tau = beta + (1 - beta) * U(0,1)` and averages the upper
tail, because larger cost means greater danger.

Each target filter evaluates mode-conditioned kinematic innovations. The five
nominal modes use Gaussian innovation likelihoods; UNKNOWN uses an explicit
multivariate Student-t likelihood. A duration-aware row-stochastic transition
matrix supplies the mode prior. Posterior normalization and the joint
previous/current mode distribution are computed in log space. Switch
probability is the posterior mass on off-diagonal mode transitions.

Only visible target histories update filters, and scripted generator behavior
names are not inputs. Belief filtering remains independent of the Phase 1
COLREGs diagnostic. In the Phase 7 learned-policy configuration,
`SceneTensorizer` joins every visible target to its belief by `target_id` and
appends six mode probabilities, switch probability, normalized entropy and
duration, and position/velocity covariance traces. The same representation is
therefore consumed by both scalar task Q and safety IQN. The no-belief ablation
retains the original eight target features and a distinct checkpoint schema.

Phase 4 adds a separate prediction path:

```text
ManeuverBelief -> duration-aware future mode sequences
                         |
                  target trajectory samples -----------.
                                                        |
15 ActionSpec values -> 15 ownship candidate rollouts  |
                         |                              |
                         `---- shared random samples ---'
                                      |
                     asymmetric domain + hull/static costs
                                      |
                         G_H(s,a), upper-tail CVaR,
                         predicted collision probability
```

Target mode and process random variates are generated once per evaluation and
reused for all candidates. Mode transitions remain action-independent in Phase
4. `G_H(s,a)` is diagnostic/predictive state and is never inserted into the
safety-IQN Bellman one-step cost. No Phase 5 safe-set intersection or action
gate is present in the Phase 4 path.

Phase 5 adds a decision-only integration layer:

```text
short-term CVaR + collision probability -> A_H --.
                                                   intersection -> A_safe
safety-IQN upper-tail CVaR             -> A_L --'        |
                                                        empty? -> minimum
                                                                  normalized
                                                                  violation
                                                         |
classification -> responsibility -> observed compliance -> phase
                                      |                 |
candidate ownship + sampled target futures -> F29 candidate compliance
                                                        |
                                            candidate rule score
                                                         |
normal: lowest rule-score band -> largest scalar task Q
emergency: smallest normalized safety risk -> task Q tie-break
```

Short- and long-timescale risks are never added. COLREGs values remain outside
reward and safety cost, and only rank actions after the safety intersection.
The Phase 5 configuration keeps action-conditioned residuals absent.

F29 is evaluated separately for every candidate and target as the Monte Carlo
mean of a documented trajectory indicator. The indicator consumes the sampled
target future, candidate ownship future, responsibility, phase, and the timing
and direction encoded by those trajectories. `NO_RISK` removes the maneuver
obligation; persistent give-way/stand-on cases test stable or timely
starboard/separation behavior respectively; emergency samples must resolve.
This is a configured canonical-scenario implementation of the specification's
abstract indicator, not a learned legal or human-response model.

Phase 6 replaces that final absence only in the configured prediction path:

```text
candidate ownship rollout + current target observation
             |
   step-indexed DCPA, TCPA, relative bearing
   encounter, responsibility, phase
   speed/longitudinal command, yaw-rate command
             |
        small residual MLP
             |
bound * tanh(raw residual logits)
             |
log(base duration transition) + bounded residual
             |
row softmax -> candidate-specific target-mode transition
```

The output layer is initialized to zero, so a new model recovers the
duration-aware base within numerical tolerance. The disabled configuration
does not instantiate or call the residual. Initial-mode uniforms, transition
uniforms, initial-state noise, and process noise remain common across all 15
candidates; only their conditioned transition probabilities can differ.

F08 features are materialized as one record per target, candidate action, and
prediction step. At step `k`, target CV position and candidate ownship
position/velocity/heading at that same step recompute DCPA, TCPA, relative
bearing, encounter classification, responsibility, and phase. F09 consumes the
matching feature record for each future transition instead of reusing one
horizon-level closest-approach summary.

The residual loss requires explicit candidate features and observed
`(source_mode, next_mode)` labels. It combines supervised negative log
likelihood with configured KL-to-base and residual-L2 terms. Phase 6 does not
infer labels from hidden target behavior-family names and does not launch a
training job.

Zero initialization is a base-model recovery condition, not evidence of active
action conditioning. Runtime models carry an in-memory supervised-update count
after explicit simulator-label optimization or validated artifact loading, so
tests can distinguish base recovery from an effectively conditioned model.

Phase 7 adds orchestration around the completed decision stack:

```text
CurriculumSchedule -> stage-resolved ACBREnv
                              |
                  Phase 5/6 gated collection
                              |
               versioned Transition / ReplayBuffer
                       /                  \
          scalar task update       safety-IQN update
                              |
 policy + target + optimizer + action-conditioned residual checkpoint

CanonicalScenarioSuite -> normal evaluator ----> self-describing report
                       `-> oracle evaluator ----> one-hot true mode/switch belief
```

`Phase7ExperimentRunner` consumes the configured environment-step budget,
warm-up, collection/update cadence, checkpoint interval, and normal-evaluation
interval. It stops exactly at every artifact boundary, writes a resolved config,
JSONL events and a self-describing manifest, and can resume to the exact total
budget. Normal periodic evaluation snapshots and restores training RNG/module
state so it cannot perturb the subsequent training trajectory.

Exploration samples only from the rule-eligible safe candidates (or the
selected minimum-violation fallback); it never promotes an unsafe action merely
for exploration. Curriculum stages select configured behavior mechanisms and
target counts deterministically from environment step and seed.

The scenario suite is configuration data, not algorithm constants. It contains
head-on, starboard crossing, port crossing, overtaking, delayed maneuver,
non-compliance, and unseen-maneuver cases. Train, validation, and unseen-test
partitions are disjoint behavior-generator families, never random trajectory
subsets from the same mechanism.

Normal evaluation passes the original structured observation to every policy
and predictor. Oracle evaluation is separately gated and replaces only
maneuver-mode probabilities, switch probability, and mode duration with
simulator truth; it does not expose oracle fields in `SceneObservation` or
replay. Reports retain the resolved config, seeds, episode count, checkpoint
content hash, per-episode records, mean, sample standard deviation, and 95%
confidence interval.

The action-conditioned residual now has an explicit Phase 7 data path:

```text
train-partition canonical scenario -> gated ownship action
        |                                  |
simulator kinematic mode labels      candidate encounter features
        `--------------- ModeTransitionRecord ---------------'
                                      |
                       supervised NLL + KL-to-base + L2
                                      |
                         bounded transition residual artifact
```

Oracle access is enabled inside this collector only to obtain source/next
kinematic-mode labels after an interaction; the policy decision receives the
normal observation. Behavior-family identity is never an input feature.

Experiment configs may use a relative `extends` parent. Dictionary fields are
merged recursively, scalar/list values are replaced, inheritance cycles and
absolute parents are rejected, and only the final resolved config is validated
and stored. Checkpoint resume restores replay, curriculum state, the complete
in-progress environment/observation/encounter phase, and all training RNGs.
Saving does not discard partial episodes or consume extra budget steps.

## Phase 8 formal risk-coordinate boundary

The simulator uses a counter-clockwise world/body convention.  In the target
body frame its transverse coordinate is positive toward physical port.  F11 in
`formal_method_spec.md` instead defines positive local transverse displacement
as physical starboard.  `AsymmetricShipDomain.formal_local_coordinates` is the
single explicit conversion boundary:

```text
formal longitudinal       = simulator body longitudinal
formal starboard-positive = -simulator port-positive transverse
```

The formal coordinate then selects `fore` for non-negative longitudinal,
`aft` otherwise, `starboard` for non-negative transverse, and `port`
otherwise.  Candidate risk and realized transition cost use this same mapping.

The production risk equations are now:

```text
per-target = lambda_domain * relu(1 - d_domain)^2
           + lambda_hit * hull_collision
dynamic    = logsumexp(eta * per-target, target_dimension) / eta
static     = lambda_static * relu(1 - minimum_clearance / safe_clearance)^2
actual     = lambda_collision * collision
           + lambda_domain * relu(1 - minimum_actual_domain_distance)^2
           + lambda_CPA * I(0 < TCPA < TCPA_max)
                        * relu(1 - DCPA / DCPA_safe)^2
```

Static `minimum_clearance` is boundary-to-boundary clearance after subtracting
the ownship and obstacle collision radii.  Static hull overlap contributes to
predicted collision probability; F14's static cost itself contains only its
specified squared proximity term.  `maximum` and `sum` dynamic aggregation
remain available only as explicitly selected ablations; bundled Phase 4-7
configs default to stable log-sum-exp with a positive `logsumexp_eta`.
