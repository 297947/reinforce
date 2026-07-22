# Evaluation status

The legacy experiment and visualization entry points are preserved:

```powershell
python run_experiments.py
python scripts/visualize_eval_episode.py
python scripts/visualize_exp_episode.py
python scripts/plot_eval_returns.py
```

They were audited but not run as full experiments in Phase 0-7. Some
visualization scripts require the user to set artifact paths.

Current validation consists only of deterministic unit tests, a five-step
legacy rollout with checkpoint forwards, a short Phase 1 CPU rollout, and one
Phase 2 CPU optimizer smoke, a short Phase 3 belief smoke, and one Phase 4
all-action prediction smoke, one Phase 5 gated decision, and one Phase 6
conditioned-transition decision, plus a Phase 7 four-step normal/oracle
integration episode. The Phase 2 CVaR
checks validate upper-tail direction and tensor interfaces only. Phase 3 Brier
and ECE checks are deterministic interface/regression tests, not dataset-level
calibration evidence. No collision-rate, success-rate, maneuver-classification
accuracy, COLREGs-compliance, or learned-policy performance claim is made.
The Phase 6 ablation and residual tests establish switching, bounds,
regularization, and reproducibility only; they do not establish behavioral
causality or prediction improvement.
Phase 7 now implements the deterministic suite and reporting interfaces. The
reference configuration is smoke scale and no scientific experiment was run.
The inheriting `phase7_research_template.json` is a runnable parameter template,
not evidence that its configured budget has been executed or is scientifically
optimal.

During automatic training, only the configured `periodic_scenario_ids` and
`periodic_seeds` are evaluated. Each periodic report is bound to the checkpoint
saved at the same exact environment step. Evaluation is non-oracle and its RNG
and module-mode effects are restored before training continues. Full normal and
oracle commands below remain explicit post-training operations. The research
template deliberately excludes `unseen_maneuver` from periodic evaluation so
the held-out behavior mechanism is not used for checkpoint selection.

Required canonical definitions are head-on, starboard crossing, port crossing,
overtaking, delayed maneuver, and non-compliance; an unseen-maneuver definition
is also present. Behavior-family train, validation, and unseen-test partitions
are disjoint generator mechanisms.

Normal and oracle commands are separate:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7.py evaluate --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --report logs\phase7_evaluation.json
.\.venv\Scripts\python.exe scripts\run_phase7.py oracle-evaluate --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --report logs\phase7_oracle.json
```

Normal evaluation cannot read true modes or switch times. Oracle evaluation
injects one-hot true maneuver modes, true switch events, and true mode duration
only into the prediction belief used by the evaluator. It never adds oracle
fields to `SceneObservation`, replay, normal training, or deployment evaluation.

Reports cover belief calibration, maneuver-switch detection, trajectory error,
candidate-risk selection/ranking utilities, collision safety, navigation,
COLREGs, and computation time. Every saved report includes the resolved config,
seeds, completed episode count, checkpoint SHA-256 identifier, per-episode
records, mean, sample standard deviation, and 95% confidence interval. Metrics
are omitted when their required oracle/counterfactual inputs are unavailable;
they are never filled with estimated results.
