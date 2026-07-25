# Phase 7 trace and Figures 1–5 assessment

## Verdict

**PASS:** Phase 7 evaluator is connected to `TraceRecorder` through a strict
read-only callback; the trace-on deterministic run produced four steps from a
real smoke checkpoint, and Figures 1–5 were generated offline from that saved
trace. This PASS certifies the visualization/data path only.

The generated case is explicitly:

```text
ENGINEERING VALIDATION ONLY
NOT A SCIENTIFIC PERFORMANCE RESULT
SMOKE-SCALE CHECKPOINT
```

It must not be described as evidence that ACBR-SIQN outperforms a baseline.

## Answers to the required questions

1. **ScenarioEvaluator接入点**：`ScenarioEvaluator.run_episode`, immediately
   after `environment.step` and after `Phase5DecisionCoordinator.decide` has
   already produced the full decision. The exact chain is documented in
   `docs/visualization_audit/phase7_evaluator_call_chain.md`.
2. **Callback只读性**：`TraceStepPayload` is frozen and detached by deep copy;
   the callback receives no environment, network, RNG, belief-filter, risk-
   evaluator, or action-selection object. Strict mode raises on callback error;
   non-strict mode records the error and disables further tracing.
3. **Trace on/off结果**: deterministic comparison passed. Episode length,
   collision, success, navigation return, path length, COLREGs metric, and
   selected-risk percentile were identical. No renderer participates in action
   selection.
4. **Candidate geometry来源**: `CandidateOwnshipRollout.rollout_all` and
   `TargetTrajectorySampler.sample_all`, retained as copies inside
   `ShortTermRiskEvaluator` after the same formal risk calculation. Levels 1–3
   are diagnostic-only; default level 0 stores no geometry.
5. **是否重采样/重算**: no. Level 3 copies the arrays already used for
   `ShortTermRiskEstimate`; it does not call an RNG, rollout, CVaR, ship-domain,
   or belief function from the visualization layer.
6. **COLREGs panel数据来源**: `Phase5Decision.rule_contexts`, candidate
   contexts, `colregs_scores`, and `DecisionGateResult.safe_actions`/
   `rule_eligible_actions`. The panel explicitly shows safety filtering before
   COLREGs ranking and task-Q selection; it does not construct a weighted sum.
7. **Figure 1–5数据一致性**: all five figures in
   `visualization_examples/paper/deterministic_case_b` are generated from the
   same saved `episode_trace.json` and the same deterministic Case B run.
8. **Checkpoint status**: the checkpoint is smoke-scale and not scientifically
   trained. The figures are engineering validation only.
9. **论文适用性**: current figures are suitable for pipeline/debugging and
   supplementary-method illustration, not performance claims or main-result
   tables. A scientifically trained checkpoint and a defined scenario study
   are still required.
10. **缺失字段**: `manifest_hash` is `not_available` because no separate frozen
    visualization manifest exists for this smoke run. Animation encoding is
    intentionally not implemented. Any absent runtime layer remains
    `not_available`; no values are fabricated.
11. **Hash状态**: checkpoint SHA256, config hash, residual artifact hash, and
    git commit are recorded in `episode_metadata.json` and each figure sidecar.
    No formal config or residual artifact was modified. The existing certified
    residual artifact is still tied to commit `7b64ea1...`; the active checkout
    is `afeb854...`.
12. **测试与审计**: full pytest passed with 126 tests; the mathematical audit
    passed F01–F30/C01–C09 evidence checks. The requested `run_rl_smoke.py`
    recheck could not start because its certified residual artifact reports a
    Git mismatch (`artifact=7b64ea1...`, `active=afeb854...`); this is an
    existing certification guard, not a visualization change. Baseline smoke
    remains previously verified PASS.

## Generated outputs

- `visualization_examples/traces/deterministic_case_b/episode_trace.jsonl`
- `visualization_examples/traces/deterministic_case_b/episode_metadata.json`
- `visualization_examples/traces/deterministic_case_b/detected_events.json`
- `visualization_examples/traces/deterministic_case_b/trace_validation.json`
- `visualization_examples/paper/deterministic_case_b/figure_01_encounter_overview.*`
- `visualization_examples/paper/deterministic_case_b/figure_02_shift_snapshots.*`
- `visualization_examples/paper/deterministic_case_b/figure_03_belief_evolution.*`
- `visualization_examples/paper/deterministic_case_b/figure_04_action_risk_matrix.*`
- `visualization_examples/paper/deterministic_case_b/figure_05_causal_chain.*`
- `visualization_examples/diagnostic/deterministic_case_b/episode_dashboard.png`
- `visualization_examples/diagnostic/deterministic_case_b/colregs_panel.png`
- `visualization_examples/validation/non_intrusive_comparison.json`
- `visualization_examples/validation/non_intrusive_comparison.md`
