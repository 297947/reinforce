# TMI-IQN implementation

## Scope and provenance

This branch implements **Threat-Directed Motion-Innovation Implicit Quantile
Network (TMI-IQN)** separately from the upstream Distance-IQN logic and the
pre-existing ACBR-SIQN extension.

- Upstream: <https://github.com/RobustFieldAutonomyLab/Multi_Robot_Distributional_RL_Navigation.git>
- User repository: `git@github.com:297947/reinforce.git`
- Branch: `feature/tmi-iqn-paper`
- Inspected upstream commit: `c189b34a725d11d8c32ec654718c002863f93e4e`
- Shared base: `889bfed3aded1fc2edc1967090517f22e14de7a0`

The MIT license, original citation, pretrained models, legacy environment,
training/evaluation entry points and visualization remain present. The
upstream-only commit was not merged because it only changes two legacy output
paths while the user branch contains seven independent commits.

## Reuse and new code

Preserved upstream code includes `marinenav_env/`, `policy/`, the original
training/evaluation scripts, pretrained models and `env_visualizer.py`. The new
method reuses only the user branch's lightweight single-ownship dynamics,
stable target IDs, independent target policies and configured 15-action grid.

New code lives under `tmi_iqn/`: risk, current-state tensorization, return IQN,
preallocated replay, agent, training/resume, evaluation scenarios, reports,
paper visualization and CPU benchmark. Root entry points are `train.py`,
`evaluate.py`, `plot_training.py`, `compare_methods.py` and `benchmark_cpu.py`.

## Formula-to-code map

All motion calculations use metres/seconds in world coordinates. Body-frame
relative observations are rotated back before comparison with world-frame EMA.

| Quantity | Implementation |
| --- | --- |
| Per-ID EMA, loss/reappearance reset | `TMIRiskTracker._commit`, `_drop_missing` in `tmi_iqn/risk.py` |
| Pre-update trend | `TMIRiskTracker.evaluate` builds `trends` before `_commit` |
| `r`, relative velocity, `d`, unit direction | vectorized arrays in `TMIRiskTracker.evaluate` |
| `q`, `q_hat` | negative direction/relative-velocity dot products |
| `omega`, `omega_hat` | 2-D cross products divided by squared distance |
| `m_q`, `m_omega` | threat-directed ReLU expressions |
| bounded `m` | `-expm1(-(m_q + lambda_omega*m_omega))` |
| `g_d`, `g_q`, `g_omega` | distance, closing and LOS gates |
| `c`, `h` | base and innovation threat products |
| per-target `R` | `1-(1-c)*(1-h)` |
| multi-target `R` | maximum per-target risk |
| `alpha` | `1-(1-alpha_min)*R**eta` |
| lower-tail action grid | `get_action_quantile_grid`, `ReturnIQN.action_values` |
| full online/target training taus | two `sample_training_taus` calls in `TMIQNAgent.update` |
| next action with `next_alpha` | `risk_sensitive_next_actions` |
| quantile Huber loss | `quantile_huber_loss` |

First observation initializes EMA and forces `m=0`. Histories use entity IDs,
never sorted array positions.

## Quantile separation and replay

Action taus are deterministic midpoints `tau=alpha*(k-1/2)/K`. Online and
target regression taus are independent uniform samples over full `[0,1]`.
Replay explicitly stores `alpha_t` and `alpha_{t+1}`; historical risk is never
reconstructed from random single frames. This is called state-dependent
lower-tail quantile evaluation, not strict dynamic-CVaR optimal control.

## No CPA leakage

`SceneVectorizer` never reads encounter diagnostics; a test proves arbitrary
DCPA/TCPA changes produce a bit-identical state. `TMIEnv` computes learning
safety cost from collision and ship-domain intrusion only. CPA-IQN is optional,
disabled, and raises `NotImplementedError` if selected.

## Baselines and ablations

Common-interface methods are scalar Double DQN, risk-neutral IQN, fixed-tail
IQN, Distance-IQN, LOS-IQN and TMI-IQN. Configured ablations remove innovation,
use ordinary speed-change magnitude, replace EMA with adjacent-frame velocity,
or retain only closing/LOS innovation. They share state, action, reward, network
scale, scenarios, seeds and training budget.

## Limitations

Long converged multi-seed experiments are not implied by smoke tests. Risk
scales and penalties require physical-domain calibration. Immediate history
reset assumes exact simulator identity/visibility. COLREGs metrics are explicit
geometric diagnostics, not a certified legal-compliance system. CPA-IQN remains
an unimplemented optional comparison and never affects TMI.
