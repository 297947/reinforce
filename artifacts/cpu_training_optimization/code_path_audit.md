# CPU training code-path audit

Status: **PASS (read-only audit)**

## Production path

```text
scripts/run_phase7_experiment.py
  -> Phase7ExperimentRunner.run
  -> Phase7TrainingRunner.collect_steps
  -> Phase5DecisionCoordinator.decide
     -> shared scene encoder
     -> task DQN forward
     -> safety IQN upper-tail CVaR
     -> COLREGs context/ranking
     -> ShortTermRiskEvaluator.evaluate_all (15 candidates)
     -> DualTimescaleDecisionGate.select
  -> ACBREnv.step
  -> ReplayBuffer.add
  -> Phase7TrainingRunner.train_updates
     -> replay.sample
     -> task update
     -> safety-IQN update
     -> target-network update
  -> checkpoint/evaluation/event writes at configured boundaries
```

## Existing measurements

The baseline profile wraps call boundaries without changing config, random draws, action count, horizon, CVaR, thresholds, or model parameters. The latest run measured 4 environment steps and 1 optimizer update.

The dominant instrumented costs were:

1. short-term Monte Carlo risk: 7.430589 s total, 60.33% of instrumented time;
2. task loss/backward: 2.440506 s, 19.81%;
3. safety IQN loss/backward: 1.930101 s, 15.67%;
4. long-term safety IQN inference: 0.432938 s, 3.51%.

Environment step, gate, COLREGs ranking, replay write, and replay sampling were each below 0.4% of instrumented time in this run.

The table is not an additive wall-clock decomposition because wrappers are nested. It is suitable for prioritization only.

## Optimization decision

The first safe target is the 15-action short-term risk path. A valid implementation must preserve common random numbers, all 15 candidates, mode propagation, target sampling, CVaR, collision probability, and action ordering. Any vectorization must therefore be implemented and tested in an isolated worktree before it can be proposed for formal continuation.
