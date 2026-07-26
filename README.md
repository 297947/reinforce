# Multi Robot Distributional RL Navigation

## TMI-IQN paper implementation

The `feature/tmi-iqn-paper` branch adds a separate implementation of
**Threat-Directed Motion-Innovation IQN**. It maintains a per-target velocity
EMA, measures only encounter-worsening closing/LOS innovation, fuses bounded
instantaneous and innovation risk, and uses the resulting state-dependent lower
return tail for action evaluation. IQN regression still learns the complete
return distribution. This is not a rename of the upstream distance-adaptive
IQN and does not use DCPA/TCPA in its policy input or learning reward.

CPU quick check and formal entry points:

```powershell
.\.venv\Scripts\python.exe train.py --config configs\smoke_test.yaml --fast-dev-run
.\.venv\Scripts\python.exe train.py --config configs\tmi_iqn.yaml
.\.venv\Scripts\python.exe evaluate.py --checkpoint runs\tmi_iqn\RUN_ID\checkpoints\best_safety.pt --scenario-set sudden_dangerous --episodes 300 --save-plots --save-video
.\.venv\Scripts\python.exe benchmark_cpu.py --config configs\cpu_fast.yaml
.\.venv\Scripts\python.exe -m pytest -q
```

See [the implementation map](docs/TMI_IQN_IMPLEMENTATION.md),
[experiment guide](docs/EXPERIMENTS.md), [visualization guide](docs/VISUALIZATION.md),
and [CPU notes](docs/CPU_OPTIMIZATION.md). Smoke checks validate code paths but
do not establish convergence or scientific performance.

### Randomized multi-target training gate

The `fix/multitarget-training-gate` workstream repairs the formerly
deterministic `frequent_risk_ranking` and `secondary_after_primary` stress
cases without changing the TMI equations, max-risk aggregation, reward,
network or 15-action grid. The old 500k checkpoint is diagnostic-only, and a
new formal 500k run is prohibited until the scenario, 20k smoke and paired
100k gates all pass.

```powershell
.\.venv\Scripts\python.exe audit_training_scenarios.py --config configs\multitarget_smoke_20k.yaml --output runs\multitarget_training_gate\scenario_audit --samples 5000
.\.venv\Scripts\python.exe diagnose_multitarget_checkpoint.py --config configs\multitarget_gate_100k.yaml --episodes-per-family 300
.\.venv\Scripts\python.exe benchmark_cpu_matrix.py --config configs\multitarget_cpu_benchmark.yaml --output runs\multitarget_training_gate\cpu_benchmark\benchmark.json
.\.venv\Scripts\python.exe train.py --config configs\multitarget_smoke_20k.yaml --run-directory runs\multitarget_training_gate\smoke_20k\tmi_iqn
.\.venv\Scripts\python.exe train.py --config configs\multitarget_gate_100k.yaml --run-directory runs\multitarget_training_gate\gate_100k\tmi_iqn
.\.venv\Scripts\python.exe train.py --config configs\gate_100k_los.yaml --run-directory runs\multitarget_training_gate\gate_100k\los_iqn
.\.venv\Scripts\python.exe train.py --config configs\gate_100k_speed_magnitude.yaml --run-directory runs\multitarget_training_gate\gate_100k\speed_magnitude_iqn
```

The evidence-backed target-set intervention is opt-in and preserves all
version-2 checkpoints:

```powershell
.\.venv\Scripts\python.exe diagnose_target_permutation.py `
  runs\multitarget_training_gate\gate_100k\tmi_iqn\checkpoints\last.pt `
  --episodes-per-family 50
.\.venv\Scripts\python.exe train.py `
  --config configs\multitarget_deepsets_smoke_20k.yaml `
  --run-directory runs\multitarget_deepsets_gate\smoke_20k_tmi_seed2026
```

See `docs/TARGET_SET_PERMUTATION_AUDIT.md`. This intervention is not yet a
validated safety improvement, and 500k training remains prohibited.

All three paired methods load the same validated scenario manifest and consume
the same seed stream. Scenario validation never uses TMI risk. The gate emits
JSON/JSONL/CSV evidence plus 300 dpi PNG and vector PDF figures under
`runs/multitarget_training_gate`; measured status and the explicit A-E decision
are recorded in `docs/MULTITARGET_TRAINING_GATE_REPORT.md` after execution.

## ACBR-SIQN extension status

This repository now also contains the incremental research implementation of
**ACBR-SIQN: Action-Conditioned Belief-Risk Safety Implicit Quantile Network**
for one learned ownship operating among independently controlled target vessels.
The original ICRA 2024 baseline below, its commands, and its pretrained models
remain available.

Implemented and CPU smoke-tested so far:

- Phase 0 baseline preservation, audit, deterministic seeding, and tests;
- Phase 1 single-ownship environment and independent target policies;
- configured 3 x 5 (15) maneuver actions with hold, hysteresis, rate limits,
  and emergency interruption;
- separate navigation reward, actual one-step safety cost, and COLREGs
  diagnostic score;
- Phase 2 masked target-set encoding with one shared scene encoder;
- scalar dueling Double DQN task values and a separate safety-cost IQN;
- versioned replay transitions, CPU optimizer updates, and versioned
  checkpoints;
- Phase 3 duration-aware maneuver transitions, five Gaussian nominal-mode
  filters, and an explicit Student-t UNKNOWN mode;
- log-space posterior normalization, probabilistic switch inference, belief
  entropy, state covariance, and deterministic calibration checks;
- Phase 4 duration-aware future mode sequences, belief-conditioned target
  trajectory sampling, and all fifteen ownship candidate rollouts;
- asymmetric ship-domain and hull/static-obstacle costs, common random numbers,
  empirical short-horizon cost distributions, upper-tail CVaR, and predicted
  collision probability;
- Phase 5 short- and long-timescale safe sets, their strict intersection, and
  minimum-normalized-violation empty-set fallback;
- separated COLREGs encounter classification, responsibility, phase,
  compliance estimate, candidate rule score, emergency override, and
  lexicographic safe action selection;
- Phase 6 candidate-action encounter features and a zero-initialized,
  bounded residual over duration-aware target-mode transition logits;
- action-conditioned/action-independent ablation switching, shared random
  variates across candidates, and explicit supervised residual-loss interface;
- Phase 7 configuration-driven curriculum, canonical maritime scenario suite,
  mechanism-level seen/validation/unseen behavior-family partitions;
- reproducible gated collection and task/safety updates, extended checkpoints,
  normal/oracle evaluation separation, metric aggregation, and JSON reports;
- versioned explicit simulator mode-transition datasets, a separated residual
  optimizer/artifact, exact-config replay/curriculum/RNG resume, and relative
  config inheritance with a research-scale template;
- ID-aligned maneuver-belief features consumed by the shared task-Q/safety-IQN
  encoder, plus a checkpoint-incompatible no-belief ablation;
- an exact environment-step budget runner with mid-episode resume, automatic
  checkpoints, RNG-isolated periodic evaluation, JSONL events, and manifests.

Not yet validated: converged training, unseen-family generalization,
calibrated predictive safety, COLREGs performance, or any scientific
performance claim. Smoke-test success is not a training result.

### Phase 0-7 installation and checks

Create a Python environment and install `requirements-smoke.txt`. On Windows,
run the following from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-smoke.txt
.\.venv\Scripts\python.exe scripts\smoke_baseline.py
.\.venv\Scripts\python.exe scripts\smoke_phase1.py --config config\acbr_siqn\phase1_single_ego.json --steps 20
.\.venv\Scripts\python.exe scripts\smoke_phase2.py --config config\acbr_siqn\phase2_safety_iqn.json
.\.venv\Scripts\python.exe scripts\smoke_phase3.py --config config\acbr_siqn\phase3_open_set_belief.json --steps 20
.\.venv\Scripts\python.exe scripts\smoke_phase4.py --config config\acbr_siqn\phase4_short_term_risk.json
.\.venv\Scripts\python.exe scripts\smoke_phase5.py --config config\acbr_siqn\phase5_safety_colregs.json
.\.venv\Scripts\python.exe scripts\smoke_phase6.py --config config\acbr_siqn\phase6_action_conditioned.json
.\.venv\Scripts\python.exe scripts\smoke_phase7.py --config config\acbr_siqn\phase7_training_evaluation.json
.\.venv\Scripts\python.exe scripts\smoke_phase7_transition_data.py --config config\acbr_siqn\phase7_training_evaluation.json
.\.venv\Scripts\python.exe scripts\smoke_phase7_experiment.py
.\.venv\Scripts\python.exe -m pytest tests -q
```

The original full training command is documented below. The Phase 2 script
collects a short replay and executes one task and one safety optimizer update.
The Phase 3 script validates online belief updates and a compatible task-model
forward. Phase 4 validates all-action stochastic short-term risk, Phase 5
validates one complete gated decision, and Phase 6 validates the conditioned
transition and its disabled ablation. Phase 7 validates one bounded
collection/update/checkpoint/evaluation chain. The experiment smoke additionally
checks exact budget and mid-episode resume. Smoke scripts do not produce a
scientifically trained policy.
See `docs/implementation_plan.md`,
`docs/migration_from_baseline.md`, and `docs/assumptions.md` for configuration,
API contracts, and known limitations.

The bounded Phase 7 training and evaluation CLI is:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7.py train --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --collection-steps 100 --updates 10
.\.venv\Scripts\python.exe scripts\run_phase7.py train --resume --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --collection-steps 100 --updates 10
.\.venv\Scripts\python.exe scripts\run_phase7.py train --resume --residual-artifact logs\transition_residual.pt --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --collection-steps 100 --updates 10
.\.venv\Scripts\python.exe scripts\run_phase7.py evaluate --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --report logs\phase7_evaluation.json
.\.venv\Scripts\python.exe scripts\run_phase7.py oracle-evaluate --config config\acbr_siqn\phase7_training_evaluation.json --checkpoint logs\phase7.pt --report logs\phase7_oracle.json
.\.venv\Scripts\python.exe scripts\run_phase7_transition_data.py collect --config config\acbr_siqn\phase7_training_evaluation.json --dataset logs\mode_transitions.pkl --scenarios head_on --seeds 71
.\.venv\Scripts\python.exe scripts\run_phase7_transition_data.py train --config config\acbr_siqn\phase7_training_evaluation.json --dataset logs\mode_transitions.pkl --artifact logs\transition_residual.pt --updates 1
```

The automatic research-budget entry point is:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7_experiment.py --config config\acbr_siqn\phase7_research_template.json --residual-artifact logs\transition_residual.pt
```

Resume with the same config/output directory and `--resume CHECKPOINT`. The
research template requires the explicitly trained residual artifact on a new
run; resumed checkpoints already contain it. Use
`phase7_research_no_belief.json` for the learned-policy belief ablation.

Evaluation reports embed the resolved configuration, seeds, episode count,
checkpoint content hash, means, sample standard deviations, and 95% confidence
intervals. Running these commands does not by itself establish scientific
validity; experimental scale and trained checkpoints remain the user's choice.
`config/acbr_siqn/phase7_research_template.json` is a validated inheriting
starting point only; loading it does not run its configured experiment budget.

This repository contains the code implementation of our ICRA 2024 paper [here](https://arxiv.org/abs/2402.11799). We proposed a Distributional Reinforcement Learning (Distributional RL) based decentralized multi-robot collision avoidance method for Autonomous Surface Vehicles, which can work safely in congested waters with unknown current disturbances. Each vehicle equipped with the trained agent makes independent action decisions based on (1) ego observation of surrounding objects including static obstacles and other vehicles, and (2) level of risk sensitivity. The performance of our approach is shown in the video [here](https://robustfieldautonomylab.github.io/Lin_ICRA24_Video.mp4).

<p align="center">
<img width="800" height="500" src="demonstration.png"> 
</p>

If you find this repository useful, please cite our paper
```
@INPROCEEDINGS{10611668,
  author={Lin, Xi and Huang, Yewei and Chen, Fanfei and Englot, Brendan},
  booktitle={2024 IEEE International Conference on Robotics and Automation (ICRA)}, 
  title={Decentralized Multi-Robot Navigation for Autonomous Surface Vehicles with Distributional Reinforcement Learning}, 
  year={2024},
  volume={},
  number={},
  pages={8327-8333},
  doi={10.1109/ICRA57147.2024.10611668}}
```

## Train RL Agents

Our proposed Distributional RL based policy model (IQN), and a traditional RL based model (DQN) used for comparison, can be trained by running the following command. You can also skip this training section and run experiments with the provided pretrained models.  

```
python train_rl_agents.py -C CONFIG_FILE [-P NUM_PROCS] [-D DEVICE]
```

Replace CONFIG_FILE with the path to the training config file. Example training config files are provided in config directory.   

-P and -D flags are optional. -P can be used to specify the number of processes to be run in parallel when training multiple models. -D can be used to specify the CPU or GPU intended to be used in training.

## Evaluate Learning Performance

We provide scripts for plotting learning performance and visualizing evaluation episodes of RL agents trained by you.

To plot learning curves, set data_dir, seeds, and eval_agents according to the corresponding trained RL models, and run the command

```
python plot_eval_returns.py
```

To visualize an evaluation episode, set eval_id and eval_episode according to the corresponding evaluation config file, and run the command

```
python visualize_eval_episode.py
```

## Run Experiments

Run the following command to perform evaluation experiments. If you want to evaluate RL agents trained on your own, set save_dir in run_experiments.py to the stored directories.

```
python run_experiments.py
```

To visualize an experiment episode, set schedule_id, agent_id, ep_id according to the experiment result file, and run the command

```
python visualize_exp_episode.py
```
