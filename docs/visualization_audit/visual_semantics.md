# Visual semantics

The shared theme uses stable meaning: dark actual trajectories, blue predicted
quantities, purple UNKNOWN/belief, green safe, red danger, orange selected,
and gray rejected/structural marks. Meaning is also conveyed with marker shape,
line style, labels, and matrix row names so grayscale output remains legible.

Runtime debug text is opt-in and never appears in paper figures. Axes use metres
and episode steps where available. A figure may omit a layer only when its trace
contains `not_available`.
