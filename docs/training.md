# Training status and commands

## Residual Artifact Preparation and Certification

This is a supervised transition-residual workflow only. It does not update the
task DQN, safety IQN, or the complete reinforcement-learning policy.

```powershell
.\.venv\Scripts\python.exe scripts\run_residual_artifact.py collect `
  --config config\acbr_siqn\residual_artifact_v1.json `
  --dataset artifacts\action_conditioned_residual\residual_dataset_v1.pkl

.\.venv\Scripts\python.exe scripts\run_residual_artifact.py train `
  --config config\acbr_siqn\residual_artifact_v1.json `
  --dataset artifacts\action_conditioned_residual\residual_dataset_v1.pkl `
  --artifact-directory artifacts\action_conditioned_residual\v1

# Run this as a separate command so Python and model state are fresh.
.\.venv\Scripts\python.exe scripts\run_residual_artifact.py certify `
  --config config\acbr_siqn\residual_artifact_v1.json `
  --dataset artifacts\action_conditioned_residual\residual_dataset_v1.pkl `
  --artifact-directory artifacts\action_conditioned_residual\v1 `
  --report artifacts\action_conditioned_residual\v1_certification.json
```

The collector preserves requested, resolved, and actually applied commands,
rejects alignment mismatches, and assigns whole trajectory groups by
`(behavior_family, scenario_id, random_seed)`. Artifact selection uses
validation NLL with early stopping. The independent certification command
strictly reloads all files, verifies hashes/schema/mappings/Git compatibility,
compares responsive and independent subsets to the zero-residual base, and
uses common random numbers with fixed ownship geometry for the target-risk
causal check.

The original long-running training entry remains:

```powershell
python train_rl_agents.py -C config/config_IQN.json -P 1 -D cpu
```

It trains the legacy multi-robot return-IQN baseline and was not run during the
Phase 0-7 implementation task.

Phase 2 provides a bounded CPU training smoke test:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase2.py --config config\acbr_siqn\phase2_safety_iqn.json
```

It collects 16 environment transitions, writes separated navigation reward and
actual safety cost to replay, executes one scalar task update and one safety-IQN
update, evaluates upper-tail cost CVaR, and round-trips a checkpoint on CPU.

Task Double DQN selects the next action with the online task network and
evaluates it with the target task network. The safety update trains on the full
cost distribution using `tau ~ U(0,1)` and environment one-step costs. Its next
action is selected by the online task head and evaluated by the target safety
head. Truncation bootstrapping is controlled by the resolved configuration and
is enabled in the Phase 2 smoke config.

This is optimizer-path validation only. The budget-driven Phase 7 training loop
is documented below; neither smoke path is a convergence or safety claim.

Phase 3 adds a bounded belief CPU smoke:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase3.py --config config\acbr_siqn\phase3_open_set_belief.json --steps 20
```

It updates one independent filter per visible target, checks posterior
normalization and covariance PSD, evaluates a finite Student-t UNKNOWN
likelihood, and runs the existing 15-action task head once. It performs no
gradient update and reports no maneuver-classification performance result.

Phase 4 provides an all-action prediction smoke:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase4.py --config config\acbr_siqn\phase4_short_term_risk.json
```

It samples duration-aware target mode/trajectory futures once, reuses them for
all fifteen candidate ownship rollouts, and checks finite empirical costs,
upper-tail CVaR, collision probabilities, non-degenerate action differences,
and deterministic CRN replay. It does not train or select an action.

Phase 5 provides a complete decision smoke:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase5.py --config config\acbr_siqn\phase5_safety_colregs.json
```

It runs task Q, safety-IQN upper-tail CVaR, all-action short-term risk,
classification/responsibility/phase/compliance/rule scoring, both safe sets,
their intersection, lexicographic selection, and one environment step. The
policy weights are freshly initialized; this validates control flow only.

Phase 6 provides the action-conditioned transition smoke:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase6.py --config config\acbr_siqn\phase6_action_conditioned.json
```

It constructs all required candidate features, verifies the bounded residual
and row-stochastic conditioned transition, runs the action-independent switch,
then completes one gated CPU decision and environment step. The residual is
zero-initialized and is not trained by this smoke.

`ActionConditionedTransitionResidual.supervised_loss` accepts only explicit
feature tensors plus source/next maneuver-mode labels. It adds configured
KL-to-base and residual-L2 regularization. Phase 7 now supplies a separately
versioned, train-partition-only simulator interaction dataset for this loss.
Behavior-family names enforce the mechanism split but never enter model input.

## Phase 7 bounded training workflow

The CPU integration smoke is:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase7.py --config config\acbr_siqn\phase7_training_evaluation.json
```

It resolves the first curriculum stage, collects one replay batch through the
dual-timescale/COLREGs gate, performs one scalar task update and one safety-IQN
update using actual environment cost, saves and reloads the policy plus Phase 6
residual, and completes one configured evaluation episode.

The bounded training CLI accepts explicit collection and update counts:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7.py train --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --collection-steps 100 --updates 10 --epsilon 0.1
```

Exploration remains inside the rule-eligible safe set. The replay retains
`navigation_reward` and `actual_safety_cost` separately; predicted `G_H` is
diagnostic only. Checkpoints contain resolved config, seed, Git revision when
available, architecture/replay versions, normalization metadata, training
step, policy/target/optimizer state, action-conditioned residual state, replay,
curriculum position, and all training RNG states.

This command provides a manually bounded workflow, not recommended experiment
duration, convergence criteria, or a trained checkpoint. Resume the exact
resolved configuration with:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7.py train --resume --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --collection-steps 100 --updates 10 --epsilon 0.1
```

Mid-episode saves retain the exact environment, observation, encounter phase,
replay and RNG state, so the next collected transition is unchanged.

## Automatic research-budget runner

First produce the explicitly supervised Phase 6 residual artifact as described
below. Then start the validated research template:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7_experiment.py --config config\acbr_siqn\phase7_research_template.json --residual-artifact logs\transition_residual.pt
```

The runner consumes `training.experiment` exactly: total environment steps,
warm-up steps, collection/update cadence, checkpoint/evaluation intervals, and
final-save behavior. The research template requires a residual artifact rather
than silently using random conditioned-transition weights. It writes under
`logging.directory/logging.run_name` unless `--output-directory` is given.

Resume from any emitted checkpoint without providing the residual again:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7_experiment.py --config config\acbr_siqn\phase7_research_template.json --output-directory logs\phase7_research_seed101 --resume logs\phase7_research_seed101\checkpoints\step_000025000.pt
```

For scheduler-controlled jobs, `--stop-environment-steps N` creates an exact
partial checkpoint at `N`; a later invocation resumes to the configured total.
The no-belief ablation is
`config/acbr_siqn/phase7_research_no_belief.json`. The bounded orchestrator
smoke is:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase7_experiment.py
```

## Explicit action-conditioned transition data

The CPU smoke for dataset serialization and one residual optimizer update is:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase7_transition_data.py --config config\acbr_siqn\phase7_training_evaluation.json
```

It also injects the trained residual into the main Phase 7 runner, performs one
task/safety update batch, and verifies that the injected residual survives the
resumable main checkpoint roundtrip.

The corresponding bounded CLI is:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7_transition_data.py collect --config config\acbr_siqn\phase7_training_evaluation.json --dataset logs\mode_transitions.pkl --scenarios head_on starboard_crossing --seeds 71
.\.venv\Scripts\python.exe scripts\run_phase7_transition_data.py train --config config\acbr_siqn\phase7_training_evaluation.json --dataset logs\mode_transitions.pkl --artifact logs\transition_residual.pt --updates 1
```

An optional `--checkpoint` on `collect` uses that policy/residual to generate
gated interactions. No unseen/validation scenario is accepted as training
data. The saved residual artifact includes dataset version/source/provenance,
resolved configuration, optimizer state, RNG state, and a SHA-256 identifier.
Inject it into a new or resumed main training chunk with
`run_phase7.py train --residual-artifact logs\transition_residual.pt ...`; the
next main checkpoint embeds those residual weights.

`config/acbr_siqn/phase7_research_template.json` inherits the smoke config and
provides a research-scale starting template. Its horizon, sample count,
curriculum boundaries, step budget, and five evaluation seeds are explicit
engineering defaults, not validated experimental choices. Loading the template
does not start training.
