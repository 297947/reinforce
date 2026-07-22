# Migration from the legacy baseline

## Compatibility boundary

The original `MarineNavEnv2`, `Robot`, DQN, IQN, replay buffer, trainer,
experiment scripts, pretrained models, and license are preserved. ACBR behavior
is selected by importing `acbr_siqn` and loading an ACBR configuration; it does
not silently change a legacy JSON file or legacy checkpoint.

| Legacy | ACBR through Phase 7 |
| --- | --- |
| All cooperative robots call one shared learned policy. | Exactly one `EgoVessel` accepts learned actions. Every target owns an independent behavior object. |
| 9 discrete acceleration/yaw-rate actions. | 15 configured longitudinal/yaw-rate commands. |
| One flattened 39-vector. | Typed structured observation with a variable-length target collection and history. |
| Task progress, collision, and goal terms share one reward. | Navigation reward, actual one-step safety cost, and COLREGs score are separate fields. |
| No action hold/hysteresis controller. | Configured hold, switching hysteresis, command delta limits, and emergency interruption. |
| Legacy return IQN samples lower quantile ranges for risk aversion. | Preserved unchanged; the new safety-cost IQN samples the upper cost tail for risk evaluation. |
| Anonymous replay 5-tuples. | Named, versioned transitions keep navigation reward and actual safety cost separate. |
| Independent DQN/IQN encoders and legacy checkpoint pairs. | One shared ACBR scene encoder feeds the scalar task head and safety-cost IQN; a versioned checkpoint stores both heads, target parameters, optimizer, config, seed, Git revision, and normalization metadata. |
| No maneuver posterior or open-set mode. | One independent duration-aware filter per visible target exposes five nominal modes plus an explicit Student-t UNKNOWN mode. |
| No all-action predictive risk interface. | All 15 ACBR actions receive an empirical `G_H(s,a)`, upper-tail cost CVaR, and collision probability using shared target samples. |
| Collision/rule effects are mixed into legacy reward or external controller logic. | Phase 5 intersects independent short/long safe sets, then applies separated COLREGs ranking and scalar task Q. |
| Target prediction is not candidate-action conditioned. | Phase 6 optionally adds a bounded residual to duration-aware transition logits while preserving an action-independent ablation. |
| Evaluation scripts do not enforce mechanism-level unseen splits or self-describing uncertainty reports. | Phase 7 provides disjoint behavior-family partitions, canonical scenarios, strict normal/oracle modes, and reports with config, seeds, checkpoint hash, mean, standard deviation, and 95% CI. |
| No maneuver belief enters the learned baseline value network. | The default Phase 7 shared encoder appends ID-aligned, label-free belief features for both task Q and safety IQN; a no-belief ablation retains the eight-feature target input. |
| Training budgets are controlled by manual legacy scripts. | The Phase 7 experiment runner stops on exact environment-step/checkpoint/evaluation boundaries and restores partial episodes without changing legacy training. |

## Legacy commands

Original entry points remain:

```powershell
python train_rl_agents.py -C config/config_IQN.json -P 1 -D cpu
python run_experiments.py
```

Those commands are long training/evaluation jobs and were not run during this
Phase 0-7 task. Their minimal components are exercised by:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_baseline.py
```

## Phase 1 command

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase1.py --config config\acbr_siqn\phase1_single_ego.json --steps 20
```

The Phase 1 `step()` result is intentionally not a legacy Gym tuple. Consumers
read named fields:

```python
result = env.step(action_index)
result.navigation_reward
result.actual_safety_cost
result.info.colregs_violation_score
```

This prevents a future trainer from accidentally using predicted risk or a
COLREGs score as the Bellman one-step safety cost.

## Phase 2 command

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase2.py --config config\acbr_siqn\phase2_safety_iqn.json
```

This command validates replay collection, one update per neural head,
upper-tail CVaR sampling, and checkpoint reload. It does not train a deployable
policy.

## Phase 3 command

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase3.py --config config\acbr_siqn\phase3_open_set_belief.json --steps 20
```

Phase 3 is enabled only by its new configuration. Phase 1 and Phase 2 continue
to return an empty belief-summary collection and retain their previous behavior.

## Phase 4 command

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase4.py --config config\acbr_siqn\phase4_short_term_risk.json
```

The resulting short-horizon costs are not legacy rewards and are not safety-IQN
one-step costs. The Phase 4 path computes them diagnostically; the Phase 5 path
also consumes them in its short-term safety gate.

## Phase 5 command

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase5.py --config config\acbr_siqn\phase5_safety_colregs.json
```

This path returns an auditable decision containing both safe sets, their exact
intersection, rule-eligible actions, fallback/emergency flags, and the selected
15-action index. It does not change legacy action selection.

## Phase 6 command

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase6.py --config config\acbr_siqn\phase6_action_conditioned.json
```

The Phase 6 switch changes only future target-mode propagation. With
`action_conditioned_transition: false`, the duration-aware base transition is
used unchanged. With it enabled, a bounded residual consumes candidate
encounter/action features while retaining shared random variates. Legacy
environment, policy, and checkpoints remain untouched.

## Phase 7 commands

```powershell
.\.venv\Scripts\python.exe scripts\smoke_phase7.py --config config\acbr_siqn\phase7_training_evaluation.json
.\.venv\Scripts\python.exe scripts\smoke_phase7_experiment.py --config config\acbr_siqn\phase7_experiment_smoke.json
.\.venv\Scripts\python.exe scripts\run_phase7.py train --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --collection-steps 100 --updates 10
.\.venv\Scripts\python.exe scripts\run_phase7_experiment.py --config config\acbr_siqn\phase7_research_template.json --residual-artifact logs\transition_residual.pt
.\.venv\Scripts\python.exe scripts\run_phase7.py evaluate --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --report logs\phase7_evaluation.json
```

Phase 7 uses only new ACBR modules. It does not reinterpret legacy replay,
9-action checkpoints, training JSON, or experiment files. Canonical scenario
reports carry their own resolved config, seeds, episode count, checkpoint hash,
and uncertainty summary rather than being mixed with legacy evaluation logs.

## Checkpoint migration

Legacy checkpoints are baseline-only:

- DQN constructor and weights use `dqn_constructor_params.json` and
  `dqn_network_params.pth`.
- IQN constructor and weights use `constructor_params.json` and
  `network_params.pth`.

They have 9-action output heads and cannot be loaded into a 15-action ACBR head
without an explicit migration method. Phase 2 does not pretend those weights
are compatible. ACBR checkpoint format version `1` begins in Phase 2 and rejects
incompatible format, architecture, replay, observation-feature schema, or
target-feature dimension. Belief-aware Phase 7 checkpoints therefore cannot be
silently loaded into the no-belief ablation, or vice versa.

## Known legacy compatibility issues

- The repository declares Gym 0.19.0, which is not readily installable on the
  available Python 3.10 toolchain. Direct `MarineNavEnv2` use was smoke-tested
  with Gym 0.26.2; Gym registration wrappers may expose API warnings.
- `MarineNavEnv2.get_action_space_dimension()` references `self.robot`, which is
  undefined. Tests use `env.robots[0].compute_actions_dimension()`.
- The DQN config contains an absolute Linux `save_dir`.
- Visualization scripts include placeholder or machine-specific paths and are
  not non-interactive smoke-test entry points.
- Legacy checkpoint files do not contain optimizer state, config, seed, Git
  revision, or replay schema metadata.
