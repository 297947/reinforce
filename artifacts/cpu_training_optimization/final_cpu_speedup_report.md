# Final CPU speedup report

Status: **PASS-A not yet claimable; audit PASS, optimization validation pending**.

1. First bottleneck: short-term Monte Carlo risk, measured at 60.33% of instrumented time.
2. Second bottleneck: task and safety optimizer forward/backward, 35.48% combined.
3. Neural-network computation: task 19.81%, safety update 15.67%, plus long-term safety inference 3.51% in the measured wrapper table.
4. Environment simulation: 0.35% (`environment.step` boundary).
5. 15-action MC risk: 60.33%; this is the primary optimization target.
6. Logging/checkpoint I/O: not present in this short run; checkpoint was not reached.
7. Thread setting: current runtime reports 6 intra-op and 6 inter-op threads; no clean sweep was run while formal training was active.
8. Logging optimization gain: not measured; no logging change was applied.
9. Safe vectorization: plausible for the 15-candidate risk path, but not yet implemented or equivalence-tested.
10. Batched network forward gain: plausible, but not yet measured.
11. `torch.compile`: not tested; PyTorch 1.12 CPU and dynamic risk shapes make it an experiment, not a default.
12. Parallel environments: not applied; RNG order, replay order, curriculum boundaries, and update-to-data ratio require an explicit next-version experiment.
13. Best single measured step/s: 0.315016 in this smoke baseline.
14. Combined optimized step/s: not reported because no validated optimization exists.
15. Speedup over the currently observed 1.69 step/s formal display: not comparable; the smoke benchmark has different load/configuration and must not be mixed with the formal run.
16. Algorithmic semantics: unchanged in the current working tree; no optimization was applied.
17. Existing 109k+ checkpoint: not tested for optimized-code compatibility; formal process remains live.
18. Restart from scratch: not recommended. First validate the isolated implementation against checkpoint loading and resume.
19. Cloud GPU migration: reasonable for wall-clock reduction, but not required to preserve the CPU experiment and should be decided separately.
20. Next command after a safe checkpoint and user approval: run the isolated-worktree equivalence benchmark, then review its report before swapping code.

The current conclusion is **not PASS-A** because an optimized implementation has not yet been validated. It is an audit-stage result: the safe next step is isolated implementation and exact-equivalence testing after the live formal run is safely stopped or reaches an approved checkpoint boundary.
