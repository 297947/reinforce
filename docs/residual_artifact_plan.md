# Residual Artifact Preparation and Certification plan

## Scope and frozen baseline

The formal-conformance baseline is commit `8cb6528`, tagged
`acbr-siqn-formal-conformance-100`. The certification work is isolated on
`train/residual-artifact-v1`. Existing audit reports and the independent
reference implementation remain read-only.

This phase trains only the action-conditioned future-mode transition residual.
It does not train the task DQN, safety IQN, or complete ACBR-SIQN policy.

## Existing modules

| Concern | Existing implementation | Disposition |
|---|---|---|
| Requested/resolved/applied action | `environment/action_space.py`, `environment/contracts.py` | Reuse; assert exact dataset alignment |
| Independent target behavior | `environment/target_behaviors.py` | Reuse and add data-generation response variants |
| Environment execution | `environment/acbr_env.py` | Reuse with an explicit data-collection response-timing switch |
| Interaction features | `risk/candidate_features.py`, `belief/action_conditioned_transition.py` | Extend with resolved action ID |
| Oracle maneuver label | `evaluation/oracle.py` | Reuse only in the collector, never policy input |
| Dataset collection | `training/transition_dataset.py` | Upgrade schema, grouping, manifest, and all partitions |
| Residual objective | `belief/action_conditioned_transition.py` | Preserve F09 base-logit residual and forward KL direction |
| Optimizer/artifact | `training/residual_trainer.py` | Replace single-file smoke artifact with certified directory artifact |
| Runtime injection | `training/phase7_runner.py`, `training/residual_trainer.py` | Retain and make strict against the certified schema |
| C04/C09 | `audit_tests/run_mathematical_audit.py`, `tests/test_runtime_dependency_c09.py` | Do not alter reference code; add persisted-artifact execution mode |

The existing `.gitignore` accidentally excluded `acbr_siqn/training/` and
`docs/training.md`; the branch anchors the legacy `training*`/`test*` output
patterns to the repository root so source modules are tracked.

## Missing work

1. Exact record fields named `requested_action_id`, `resolved_action_id`,
   `executed_speed_command`, and `executed_yaw_rate_command`.
2. Resolved-action one-hot input and a schema-stable feature order.
3. Rejection (not silent storage) of any resolved/action-command mismatch.
4. Coverage of responsive and weak/independent target behavior families.
5. Trajectory-group splitting by `(behavior_family, scenario_id, random_seed)`
   into train, validation, independent test, and unseen-family test.
6. Dataset manifest with group assignments, counts, schema, and SHA-256.
7. Early stopping selected by validation NLL, with NLL, accuracy, Brier, ECE,
   forward KL, parameter norm, gradient norm, and per-family/subset metrics.
8. Certified multi-file artifact, strict compatibility checks, and independent
   fresh-process validation from disk.
9. Persisted-artifact C04/C09 plus unchanged full regression and mathematical
   audit execution.

## Dataset contract

Each supervised record has the following provenance and payload:

```text
data_version
behavior_family
responsiveness (action_responsive | action_independent)
scenario_id
random_seed
trajectory_id
episode_index
environment_step
target_id
requested_action_id
resolved_action_id
executed_speed_command
executed_yaw_rate_command
interaction_features
source_mode
next_mode
source_duration
split
alignment_status
```

The requested action is provenance only. Model input contains the resolved
action ID and executed commands. A record is rejected when its feature action
or commands do not equal the environment `ActionDecision`.

## Behavior coverage

Action-responsive collection covers COLREGs-compliant response, delayed
compliance, close-quarters emergency response, maintain-course following early
ownship give-way, maneuver following ownship inaction, and return-to-course.
Weak/independent coverage includes non-cooperative hold, fixed CV, fixed CA,
fixed CT, and externally scripted sudden switch. Behavior family is retained
for slicing and splitting but is not a model input.

## Split contract

No timestep-level random split is allowed. A stable hash assigns complete
trajectory groups keyed by `(behavior_family, scenario_id, random_seed)`.
Known families are assigned across train/validation/independent-test by
configured seed groups. Configured unseen families are assigned only to the
unseen-family test. Validation/test groups are never sampled by the optimizer.

## Training target

For each record, the duration-aware base transition matrix is computed from the
source mode duration. The network predicts a bounded residual over every
source/destination pair, and the source row is supervised by `next_mode`.
The production F09 convention remains:

```text
Pi_action = softmax(log(Pi_base) + bounded_residual(features))
loss = cross_entropy(next_mode, Pi_action)
       + lambda_KL * KL(Pi_action || Pi_base)
       + lambda_L2 * mean(residual^2)
```

This is the unchanged formal specification and independent-reference
convention. The forward KL direction `Pi_action || Pi_base` is not reversed.

## Validation and acceptance metrics

Report train/validation/test NLL, accuracy, multiclass Brier score, ECE,
forward KL, residual/parameter norm, and gradient norm. Report the same metrics
per family and for action-responsive and action-independent subsets. Compare
against the zero-residual base on identical records. Acceptance additionally
requires responsive NLL improvement, bounded independent-family degradation,
candidate-action matrix differences in a plausible scene, CRN-isolated changes
in mode frequencies/target trajectories/short-term risk, exact pre/post-save
output equality, and no group leakage or action mismatch.

## Artifact structure

```text
artifacts/action_conditioned_residual/v1/
  residual_model.pt
  config.yaml
  feature_normalization.json
  feature_schema.json
  mode_mapping.json
  action_mapping.json
  data_manifest.json
  train_metrics.json
  validation_metrics.json
  test_metrics.json
  git_commit.txt
  dependency_snapshot.txt
  artifact_sha256.txt
```

The model payload uses strict state loading and records architecture, data,
normalization, feature-schema, mode-order, action-mapping, and Git compatibility
versions. `artifact_sha256.txt` hashes every other artifact file in a canonical
order.

## Verification commands

The implementation will provide bounded `collect`, `train`, and `certify`
commands. Certification runs in a new Python process, loads only files from the
artifact directory, compares the zero-residual base, performs the CRN causal
chain, and emits a machine-readable report. Afterwards the unchanged full
pytest suite and `audit_tests/run_mathematical_audit.py` are run.
