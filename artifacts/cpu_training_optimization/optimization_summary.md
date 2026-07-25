# Optimization summary

Current status: **PASS-A pending isolated optimization validation**.

Measured baseline: 0.315016 environment steps/s in the 4-step/1-update smoke benchmark. No optimized throughput is reported because no optimization was safely applied while the formal training process was live.

Recommended order after the formal run reaches a safe checkpoint boundary:

1. vectorize the 15-candidate short-term risk path in the isolated worktree;
2. batch task/safety candidate network forwards;
3. run a bounded CPU thread sweep;
4. evaluate `torch.compile` only as an experiment;
5. compare exact values, action selection, checkpoint/resume, and NaN/Inf behavior.

Only a change that passes semantic equivalence and checkpoint compatibility may be considered for continuation from the existing checkpoint.
