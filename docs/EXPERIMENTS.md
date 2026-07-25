# TMI-IQN experiments

## Installation and commands

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-smoke.txt
```

Fast code-path check (not a research result), formal training and resume:

```powershell
.\.venv\Scripts\python.exe train.py --config configs\smoke_test.yaml --fast-dev-run
.\.venv\Scripts\python.exe train.py --config configs\tmi_iqn.yaml
.\.venv\Scripts\python.exe train.py --config configs\tmi_iqn.yaml --resume runs\tmi_iqn\RUN_ID\checkpoints\last.pt
```

Evaluation, plotting, comparison, CPU benchmark and tests:

```powershell
.\.venv\Scripts\python.exe evaluate.py --checkpoint runs\tmi_iqn\RUN_ID\checkpoints\best_safety.pt --scenario-set sudden_dangerous --episodes 300 --output runs\tmi_iqn\RUN_ID\evaluation --save-plots --save-video
.\.venv\Scripts\python.exe plot_training.py --run runs\tmi_iqn\RUN_ID
.\.venv\Scripts\python.exe compare_methods.py --experiment-root runs --scenario-set all --output reports\comparison
.\.venv\Scripts\python.exe benchmark_cpu.py --config configs\cpu_fast.yaml --output reports\cpu_benchmark.json
.\.venv\Scripts\python.exe -m pytest -q
```

TensorBoard:

```powershell
.\.venv\Scripts\tensorboard.exe --logdir runs
```

Run baselines/ablations by replacing the config with `dqn.yaml`, `iqn_rn.yaml`,
`iqn_fixed.yaml`, `distance_iqn.yaml`, `los_iqn.yaml`, or any
`ablation_*.yaml` file.

## Run and checkpoint layout

Each run stores immutable resolved config, metadata, Git/environment/command
provenance, periodic and best/last checkpoints, metrics, plots, trajectories,
videos, logs and reports below `runs/<method>/<timestamp>_seed<seed>/`.

Checkpoints contain online/target networks, optimizer, update counter, episode,
global step, epsilon, replay, per-ID EMA, Python/NumPy/PyTorch RNG states and
best scores. Resume appends existing CSV files. Ctrl+C saves `interrupt.pt`;
other training errors attempt `failure.pt` and mark metadata failed.

## CSV fields

- `train_episodes.csv`: episode/step, reward/length, outcome, minimum distance,
  path/time, cumulative turn/speed change, alpha range, mean R/m/c/h, epsilon,
  steps/s.
- `train_updates.csv`: update/step, raw/smoothed loss, absolute TD error,
  gradient norm, learning rate and replay size.
- `risk_statistics.csv`: mean `m_q`, `m_omega`, `m`, `c`, `h`, `R`, alpha
  range and activation rate.
- `evaluations.csv`: reward, outcome, distance/path, response, domain intrusion
  and COLREG diagnostics.
- `checkpoint_scores.csv`: scores used to select best checkpoints.

## Metrics and scientific integrity

Safety includes collision/success, minimum distance, domain intrusion and
post-maneuver collision. Response time starts at the scripted maneuver and
requires an actual ownship action change followed by improved closing speed;
risk-formula changes alone do not count. Efficiency includes time, path, speed,
turn, speed change and switches. COLREGs uses documented geometric rules only.

Reports contain per-episode rows and per-scenario mean, sample standard
deviation and 95% confidence interval. Smoke measurements are labeled as such;
unrun or converged performance is never fabricated.
