# Upstream comparison

The upstream visualization path at `origin/main` uses `env_visualizer.py` to
construct `MarineNavEnv2`, draw multiple cooperative robots, LiDAR beams,
trajectories, action labels, legacy IQN return distributions, and DQN values.
The current branch preserves that file and its baseline scripts.

Compared with upstream, the ACBR branch adds the environment, belief, prediction,
risk, safety-IQN, COLREGs, and gated action modules, but previously had no
trace-backed visualization adapter for those outputs. The only visualization
script changes before this task were path edits in
`scripts/visualize_exp_episode.py` and `scripts/plot_eval_returns.py`.

Therefore the resemblance is primarily inherited scene/trajectory presentation,
not evidence that the ACBR mechanism was already visualized.
