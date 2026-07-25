# Visualization entrypoints

## Audited legacy entrypoints

| Path | Entry | Data/output | Inherits upstream | Environment mutation | Paper suitability |
|---|---|---|---:|---:|---:|
| `env_visualizer.py` | `EnvVisualizer.init_visualize`, `plot_graph`, `plot_robots`, `plot_qvalues`, `plot_dist` | `MarineNavEnv2`, robot trajectories, legacy DQN/IQN values; matplotlib/video frames | Yes | Yes: constructs and resets `MarineNavEnv2` | Debug/legacy comparison |
| `scripts/visualize_eval_episode.py` | `EnvVisualizer` evaluation mode | legacy episode result JSON | Yes | Through visualizer | Supplement only |
| `scripts/visualize_exp_episode.py` | `EnvVisualizer` experiment mode | experiment JSON | Mostly | Through visualizer | Supplement only; contains machine path |
| `scripts/plot_eval_returns.py` | matplotlib return/success plots | legacy evaluation files | Yes, with path edits | No | Legacy baseline only |

## New explicit entrypoints

| Path | Entry | Data/output | Mutation |
|---|---|---|---:|
| `visualization/trace_recorder.py` | `TraceRecorder.record_step` | formal observation, decision, step result; JSON-safe `EpisodeTrace` | No |
| `visualization/runtime_renderer.py` | `render_step` | one `StepTrace`; matplotlib axes | No |
| `visualization/episode_dashboard.py` | `build_dashboard` | archived trace; diagnostic figure | No |
| `visualization/paper_figures.py` | `figure1_encounter`, `figure3_belief_evolution`, `figure4_risk_matrix`, `figure5_causal_chain` | archived trace; static figures | No |
| `scripts/render_acbr_trace.py` | CLI | trace JSON -> PDF/SVG/600-DPI PNG + metadata | No |

The audit was performed against `origin/main` at `889bfed` and local `HEAD`
`afeb854`. The current branch contains the original visualizer unchanged, while
the new ACBR modules are separate adapters.
