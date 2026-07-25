# TMI-IQN repository audit

Audit date: 2026-07-25. Development repository: `git@github.com:297947/reinforce.git`.
The checked-out default branch was `train/small-pilot-v1`; work is isolated on
`feature/tmi-iqn-paper`. The working tree was clean before modification.

## Repository relationship and provenance

- Upstream repository: <https://github.com/RobustFieldAutonomyLab/Multi_Robot_Distributional_RL_Navigation.git>
- Upstream main commit inspected: `c189b34a725d11d8c32ec654718c002863f93e4e`.
- Shared ancestry: `889bfed3aded1fc2edc1967090517f22e14de7a0`.
- At audit time, upstream was one commit ahead of the shared base and the user
  default branch was seven commits ahead. The upstream-only commit changes the
  two legacy JSON save paths; it was deliberately not merged.
- The MIT license, original README attribution, pretrained models, legacy
  environment, DQN/IQN and evaluation scripts remain unchanged.

## Runtime map

| Concern | Existing implementation | Finding / TMI disposition |
| --- | --- | --- |
| Legacy training | `train_rl_agents.py`, `policy/trainer.py` | Preserved as the original six-robot baseline. |
| Legacy evaluation | `run_experiments.py`, `policy/trainer.py` | Preserved; its visualization is not copied into the new paper renderer. |
| Legacy dynamics/environment | `marinenav_env/envs/marinenav_env.py`, `marinenav_env/envs/utils/robot.py` | Nine actions, shared learned policy, mixed task/safety reward. Preserved for reproduction. |
| Single-ownship environment | `acbr_siqn/environment/acbr_env.py` | Reused as a dynamics/scenario adapter: stable target IDs, independent target policies and 15 actions. |
| Dynamic targets | `acbr_siqn/environment/target_vessel.py`, `target_behaviors.py` | Reused. Target identity is the entity `target_id`, never sorted-array position. |
| Structured observation | `acbr_siqn/environment/contracts.py`, `observation_builder.py` | Reused, but TMI tensorization excludes `encounters`, DCPA, TCPA, beliefs and histories. |
| Legacy return IQN | `policy/IQN_model.py` | Samples `tau = U(0,1) * cvar`; retained only as an upstream baseline. |
| Legacy distance risk | `policy/agent.py::adjust_cvar` | Nearest-distance scaling only; named `Distance-IQN`, never TMI-IQN. It can produce a negative `cvar` after overlap. |
| Legacy IQN update | `policy/agent.py::train_IQN` | Online/target taus default to full `[0,1]`, but the target action is selected by per-quantile maxima from the target network. No online Double-IQN action selection and no replayed `next_alpha`. |
| Legacy replay | `policy/replay_buffer.py` | Python deque of anonymous 5-tuples; no alpha, diagnostics, preallocation or versioned resume. |
| Target update | `policy/agent.py::soft_update` | Polyak copy; default `TAU=1.0`, invoked by the legacy trainer interval. |
| Existing logs/checkpoints | `policy/trainer.py`, model `save()` methods | NPZ evaluation and model weights only; optimizer/RNG/replay/progress are not fully restorable. |
| Existing visualization | `env_visualizer.py`, `scripts/visualize_*.py` | Preserved as upstream-derived baseline visualization. New TMI plots use an independent renderer and do not display CPA. |

## Baseline verification and platform

The unmodified baseline smoke command completed on CPU:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_baseline.py
```

It produced six 39-dimensional states, nine actions, DQN shape `(1, 9)`, IQN
shape `(1, 8, 9)`, taus `(1, 8, 1)`, and five finite environment steps.
The isolated verification environment uses Python 3.12, PyTorch 2.5.1+cpu,
NumPy 1.26.4, MKL, MKL-DNN and OpenMP with AVX2.

## TMI implementation map and compatibility decisions

New code lives under `tmi_iqn/` and root CLI entry points. The implementation
uses the current target velocity and the pre-update per-ID EMA velocity to
compute threat-directed innovation, then updates EMA only after the risk value
has been consumed. The IQN action grid is deterministic in `[0, alpha]`, while
online and target training taus are independently sampled across full `[0,1]`.
Replay stores `alpha` and `next_alpha`; random single-frame replay samples never
reconstruct historical risk.

The TMI policy input includes ownship, goal, current, static geometry, and
per-target relative position/velocity/heading/speed/mask. It excludes the
existing encounter diagnostics, so DCPA/TCPA cannot leak into the main model.
The environment's configurable dangerous-CPA safety weight is forced to zero
for TMI runs. Collision and ship-domain penalties remain in the common learning
reward so the return distribution represents navigation safety outcomes.

The main compatibility risks are checkpoint incompatibility with both legacy
IQN and ACBR-SIQN, Gym 0.26 warnings in the legacy baseline, and the need to
calibrate `q0`, `omega0`, activation distances and safety penalties through
real experiments. No converged experiment result is claimed by this audit.

Full-repository `pytest` collection also exposes a pre-existing user-branch
defect: `acbr_siqn/training/__init__.py` and
`tests/test_experiment_runner.py` import
`acbr_siqn/training/experiment_runner.py`, but that file has never existed in
the reachable Git history. Nine legacy/ACBR test modules consequently stop at
collection. This branch does not invent that unrelated experiment runner. The
original baseline smoke and all dedicated TMI tests are executed separately and
reported with their actual outcomes.
