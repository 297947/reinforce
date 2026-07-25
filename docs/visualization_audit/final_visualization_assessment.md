# Final visualization assessment

## Scope and evidence

This assessment compares local `HEAD` `afeb8540d2ba08ac865f8b765363744430ac61f1`
with the fetched upstream `origin/main` at `889bfed`. The working tree already
contained user changes unrelated to visualization; they were not modified.
No training, pilot, evaluation, checkpoint, residual artifact, frozen manifest,
or formal experiment configuration was changed.

## Findings

1. **Where current visuals resemble upstream.** The preserved
   `env_visualizer.py` retains the upstream matplotlib layout, Cartesian
   trajectory display, robot markers, optional Q/distribution panels, and frame
   generation. This is confirmed by direct `git diff origin/main...HEAD`.
2. **Reasonable inheritance.** Cartesian axes, vessel/obstacle primitives,
   trajectory lines, matplotlib export, and deterministic frame rendering are
   neutral conventions and remain useful.
3. **Method-identifiability risk.** Legacy multi-robot/shared-agent language
   and legacy IQN return panels can make an ACBR-SIQN reader infer the original
   navigation method. They are now explicitly separated from the new package.
4. **Information changed in this task.** A versioned trace boundary now records
   formal observation, belief summaries, prediction payloads, candidate risk,
   safe masks, COLREGs diagnostics, action identity, separated reward/cost,
   termination, and optional oracle truth. A unified theme and metadata sidecar
   make these semantics stable across runtime and paper figures.
5. **Algorithm correspondence.** Belief fields come from `ManeuverBelief`;
   risk fields from `ShortTermRiskEstimate` and `Phase5Decision`;
   `A_H/A_L/A_safe` come from `DecisionGateResult`; COLREGs fields come from
   `Phase5Decision.rule_contexts` and `colregs_scores`; action/outcome fields
   come from `ActionDecision` and `StepResult`.
6. **Engineering-only changes.** Centralized colors, typography, export formats,
   JSON serialization, hashing, and frame output improve reproducibility but do
   not claim scientific evidence.
7. **Causal chain visibility.** Figure 5 reports which trace-backed layers are
   actually present in the run. It does not invent a transition; a complete
   chain requires a real evaluator trace containing each layer.
8. **Synthetic-data audit.** No figure generator creates training curves,
   probability curves, risk values, or ground-truth modes. Normal traces reject
   ground truth and write `not_available`. Figures consume archived values only.
9. **Non-intrusiveness.** The recorder is an observer and the renderers consume
   `StepTrace`; they do not call the environment, consume RNG, select actions,
   alter replay, or recompute formal risk.
10. **Not-yet-available layers.** The current first implementation does not yet
    receive candidate rollout geometry, explicit executed-command fields from a
    Phase 7 callback, or a dedicated COLREGs ranking panel. These are recorded
    as unavailable/pending rather than approximated.
11. **Paper candidates.** Figure 1 (encounter geometry), Figure 3 (belief),
    Figure 4 (risk matrix), and Figure 5 (causal evidence) are suitable starting
    points for paper figures only after a real trace and scientific review.
    The dashboard, runtime renderer, and frame output are debugging or
    supplementary material surfaces.
12. **Current conclusion.** The work is not yet a full end-to-end paper-ready
    visualization integration because the evaluator has not been wired to emit
    a complete ACBR trace and Figure 2 continuous decision snapshots is not yet
    implemented as a dedicated generator.

## Verdict

**FAIL:** the repository now has a method-driven visualization foundation and
the legacy baseline remains comparable, but the complete ACBR-SIQN causal chain
is not yet demonstrated by an integrated real episode trace. The concrete
remaining items are: evaluator callback integration; candidate rollout geometry
capture; explicit requested/resolved/executed command mapping; dedicated
COLREGs ranking panel; Figure 2 snapshot generator; and a real deterministic
trace example produced by the formal path.
