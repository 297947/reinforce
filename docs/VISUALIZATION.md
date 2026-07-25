# TMI-IQN visualization

The renderer in `tmi_iqn/visualization.py` is new; it does not copy upstream
`env_visualizer.py`, which remains available for baseline reproduction.

`plot_training.py` generates raw/smoothed quantile Huber loss, loss plus TD
error, reward, success/collision, minimum-distance, path-efficiency and
evaluation curves. Loss PNGs also have vector PDF versions. Output is 300 dpi.
Loss is not treated as a standalone convergence criterion.

`evaluate.py --save-plots` creates a low-saturation maritime top view with
hulls, headings, histories, goal, safety boundary and maneuver marker. It never
draws predicted paths, DCPA or TCPA for TMI. Sudden scenarios also create four
grouped panels for `q/q_hat`, `omega/omega_hat`, `m_q/m_omega/m`, `c/h/R/alpha`,
distance and action, with a shared event line. PNG and PDF are both saved.

`--save-video` writes MP4 via `imageio-ffmpeg`; explicit FFmpeg/runtime failures
fall back to GIF. Animation is disabled during training. `--language en|zh` is
supported; Chinese labels use Noto Sans CJK SC, Microsoft YaHei or SimHei, and
fall back to English when no CJK font exists to avoid glyph-warning floods.

The palette is colorblind-safe blue/orange/green/magenta with restrained line
weights and no decorative elements that reduce paper readability.
