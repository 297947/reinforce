# CPU profiling report

The first measured bottleneck is the short-term Monte Carlo risk evaluator, not environment simulation or logging. It consumes 60.33% of the instrumented boundary time in the fixed smoke benchmark. Task and safety optimization together consume 35.48%.

This identifies the first optimization candidate but does not justify a change yet: the action loop has strict semantic constraints, including 15 candidates, common random numbers, action-conditioned mode propagation, collision probability, and upper-tail CVaR. The next isolated-worktree experiment should batch candidate computations while comparing every per-action numerical output and selected action against the current path.

No `torch.compile`, thread sweep, logging change, candidate reduction, MC reduction, horizon reduction, safety bypass, or formal configuration change was applied.
