# Phase 7 evaluator call chain

The verified call chain is:

```text
ScenarioEvaluator.run_episode
  -> CanonicalScenarioSuite.build_config
  -> ACBREnv(...).reset
  -> Phase5DecisionCoordinator.decide(observation)
       -> SceneTensorizer / task DQN / safety IQN
       -> ShortTermRiskEvaluator.evaluate_all
            -> CandidateOwnshipRollout.rollout_all (15 actions)
            -> TargetTrajectorySampler.sample_all (shared formal CRN)
            -> asymmetric domain / collision / G_H / upper-tail CVaR
       -> ColregsRuleScorer.score_candidate_contexts
       -> DualTimescaleDecisionGate.select
            -> A_H ∩ A_L -> COLREGs ranking -> scalar task-Q tie-break
  -> ACBREnv.step(selected_action, emergency_redecision=decision.emergency)
  -> StepResult.observation / StepResult.info.action / rewards / costs
  -> TraceStepPayload.detached()
  -> TraceRecorder.record_payload
```

The callback is invoked only after `environment.step`. The payload separates:

| Trace field | Formal source |
|---|---|
| `pre_decision_state` | `SceneObservation` at step `t` |
| belief | `SceneObservation.belief_summaries` used by the coordinator |
| candidate action information | `Phase5Decision.gate`, `task_q_values`, `short_term_risk` |
| short-term risk | `ShortTermRiskEstimate.upper_tail_cvar` and collision probability |
| long-term risk | `Phase5Decision.long_term_cvar` from safety IQN |
| safe masks | `DecisionGateResult.short_term_safe_actions`, `long_term_safe_actions`, `safe_actions` |
| COLREGs | `Phase5Decision.rule_contexts`, candidate contexts, scores |
| requested/resolved/executed | `StepResult.info.action` |
| post-step state | `StepResult.observation` and separated reward/cost/termination |
| candidate geometry | copies produced inside `ShortTermRiskEvaluator` from the already-used rollout/sample arrays |

`trace_diagnostics_level=0` is the default and adds no diagnostic copies.
Level 1 stores candidate ownship trajectories, Level 2 adds target prediction
means, and Level 3 adds the target Monte Carlo arrays. The formal risk values
are computed exactly once and diagnostics do not call an RNG.

Normal evaluation never receives ground truth. A separate trace-only provider
may record simulator truth for evaluation annotation when explicitly requested;
it is not passed to `Phase5DecisionCoordinator`.
