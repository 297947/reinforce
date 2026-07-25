# Phase B call-chain profiling

## Verified entry point

`.\.venv\Scripts\python.exe scripts\run_small_pilot.py --help`

The entry point accepts only `--phase {A,B,C,D,all}`, `--output`, and
`--replay-steps`. It does not expose `--steps`, `--environment-steps`, or
`--seed`; no unsupported arguments were invented.

## Production path audited

The bounded harness `scripts/profile_phase_b.py` wraps production method
boundaries with `time.perf_counter()` and leaves configuration, random draws,
action mapping, risk thresholds, horizon, sample count, residual weights, and
model parameters unchanged. It records environment stepping, observation
construction, short-term risk evaluation, long-term safety-IQN inference,
safety gate, COLREGs ranking, replay operations, task update, safety-IQN update,
and checkpoint save when those boundaries are exercised.

The requested 64-step Pilot run was started with the inherited research-scale
configuration (`horizon_steps=24`, `trajectory_samples=128`) but was stopped
after extended CPU execution before it produced a complete artifact. This is
recorded as incomplete profiling, not as a successful full-budget run.

## Completed bounded evidence

| Path | Budget | Result |
|---|---:|---|
| `artifacts/performance_profiling/pilot_decision` | Pilot config, 2 environment steps, 0 updates | decision path completed; short-term risk was 99.57% of instrumented boundary time |
| `artifacts/performance_profiling/smoke_training` | smoke config, 4 environment steps, 1 update | task and safety updates completed; short-term risk 68.23%, task backward 9.95%, safety backward 15.14% |

These are engineering profiling measurements, not scientific performance
results. The two configurations must not be pooled as one benchmark.
