# Final profiling assessment

## FAIL: temporarily do not enter formal single-seed Phase B

The production call chain was inspected and bounded profiling completed, but
the full Pilot profiling budget did not complete on CPU. The 64-step run using
the actual inherited Pilot configuration was stopped after prolonged execution
without changing its formal sample count or horizon. Therefore the required
profiling acceptance condition is not met.

### Findings

1. The real `run_small_pilot.py --help` interface is `--phase`, `--output`, and
   `--replay-steps` only.
2. Pilot decision profiling (2 steps, seed 101) measured short-term Monte Carlo
   risk at 3.791856 s/call and 99.57% of instrumented time.
3. Smoke training profiling (4 steps, seed 71, one update) exercised replay
   sampling, task update, safety-IQN update, and finite execution. Short-term
   risk was 68.23%; task backward was 1.6262286 s and safety backward was
   2.4753502 s.
4. No optimization was applied. No Monte Carlo count, prediction horizon,
   CVaR/safety threshold, collision threshold, ship domain, action mapping,
   belief update, residual artifact, or scenario manifest was changed.
5. The existing certification material reports the residual artifact and
   manifest hashes as preserved, but a complete profiling equivalence report
   for this task was not produced.

### Required next step

Run the full production profiling with an explicitly approved wall-time budget
or an approved profiling-only execution environment, then generate the strict
on/off equivalence report. Until that succeeds, do not run the 1,000--2,000
step Phase B smoke or the 20,000-step formal Pilot B.
