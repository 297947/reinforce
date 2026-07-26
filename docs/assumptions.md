# Engineering assumptions

## Multi-target training-gate assumptions (2026-07-26)

- The two repaired multi-target families use reserved, non-overlapping seed
  streams for training-manifest sampling and frozen-checkpoint diagnostics.
  Scenario validation is method-independent and never reads TMI risk values.
- A scenario target keeps the same string ID for its full episode. Observation
  slots may change because the preserved environment sorts visible targets by
  distance; EMA state is therefore audited by ID rather than slot.
- The primary response-time metric requires a changed action to persist for a
  configured number of decisions.  The auxiliary effective response additionally
  requires an improvement in closing rate, LOS rate, predicted short-horizon
  separation, or observed separation trend.  Alpha changes are not responses.
- Solvability is an engineering admission check using the real 15-action
  dynamics and bounded finite-depth action sequences. It is withheld from policy
  state and reward and is not reported as learned-policy performance.
- The gate comparison keeps the existing return-IQN reward, lower-return-tail
  action evaluation, architecture, 15 actions, max target-risk aggregation, and
  all TMI equations unchanged. Any later core-method change requires separate
  causal evidence and is not authorized by this repair.

## TMI-IQN branch scope (2026-07-25)

The explicit user request for TMI-IQN supersedes the earlier ACBR-SIQN method
scope on `feature/tmi-iqn-paper`. Existing ACBR code is preserved; only its
single-ownship dynamics, stable target identities and independent target
policies are reused. TMI policy state excludes beliefs, trajectory prediction,
DCPA and TCPA. Collision and ship-domain cost are subtracted from navigation
reward for return-IQN learning; the configurable CPA cost is forced to zero.

Target loss/reappearance resets EMA immediately because the current simulator
has exact entity visibility and identity. Physical sensing deployments may add
an explicitly tested occlusion grace period without changing the formulas.

These assumptions are conservative, configuration-visible, and limited to
Phase 0-7.

1. World coordinates use +x east, +y north, and positive heading/yaw
   counter-clockwise. Port commands therefore have positive yaw rate and
   starboard commands negative yaw rate.
2. Longitudinal commands are lightweight surge acceleration commands, matching
   the legacy dynamics. A full MMG model is explicitly deferred.
3. Command delta limits represent actuator command-rate limits per environment
   decision. Emergency interruption bypasses hold and switching hysteresis but
   retains physical command-rate limits.
   Navigation smoothness uses the squared change of both applied physical
   command components after normalizing each by its configured maximum.
4. The neutral reset action is `maintain + straight`. The first non-neutral
   command must satisfy switching hysteresis; the neutral action has already
   satisfied minimum hold at reset.
5. Phase 1 uses a symmetric target-vessel safety domain. Configured fore/aft/
   port/starboard asymmetric domains and candidate rollouts are Phase 4 work.
6. Dangerous CPA is computed from constant-velocity relative motion over a
   configured finite horizon. It is an actual current-transition diagnostic in
   Phase 1, not the future candidate-action distribution `G_H(s,a)`.
7. Collision safety cost includes target-hull and static-obstacle overlap.
   Ship-domain intrusion and dangerous CPA are evaluated only against target
   vessels.
8. The Phase 1 COLREGs score is a separate, bounded executed-action diagnostic
   based on imminent encounter geometry. It is not the Phase 5 encounter state
   machine and is never added to reward or safety cost.
9. `UNSEEN_TEST_BEHAVIOR` is an explicitly held-out deterministic oscillatory
   generator. Its presence establishes an interface; it is not evidence of
   unseen-behavior generalization.
10. True scripted behavior names are retained in diagnostics for testing and
    oracle evaluation preparation, but are not included in the normal
    `SceneObservation` target features.
11. The initial Phase 1 scenario is configuration-defined with optional seeded
    spawn jitter. This makes reset determinism testable without claiming that a
    full scenario curriculum has been implemented.
12. The local test environment is `.venv` with CPU PyTorch. Full training,
    convergence, safety improvement, and scientific evaluation are not implied
    by smoke-test success.
13. Phase 0-6 and the Phase 7 no-belief ablation retain eight observable target
    features. The default Phase 7 learned architecture appends eleven
    configuration-scaled belief/uncertainty features. Checkpoints distinguish
    these input schemas; dataset-derived normalization remains future work.
14. Safety-IQN Bellman training samples the full `U(0,1)` distribution.
    Upper-tail sampling is an explicit evaluation operation with
    `tau = beta + (1 - beta) * U(0,1)`; lower-tail sampling exists only as a
    regression-test helper.
15. Phase 2 selects bootstrap actions from the online task head. The target task
    head evaluates scalar navigation value, while the target safety head
    evaluates cumulative actual cost for that selected action.
16. The Phase 2 smoke config bootstraps time-limit truncations but not terminal
    transitions. This behavior is configuration-visible.
17. Phase 3 filters the observable world-frame target history state
    `(x, y, vx, vy)` with lightweight four-state EKF-style filters. It does not
    access scripted behavior labels.
18. Nominal acceleration and turn-rate magnitudes use the configured target
    dynamic bounds. Positive turn is port/left and negative turn is
    starboard/right, matching the environment convention.
19. Mode duration increases the diagonal persistence probability up to a
    configured maximum. This conservative semi-Markov approximation suppresses
    one-step posterior flicker without claiming a learned human duration model.
20. UNKNOWN uses CV state propagation with inflated process uncertainty and an
    explicit Student-t innovation likelihood. It is not simulated only by
    random future samples.
21. `mode_duration` is the rounded expected duration of the current dominant
    mode. Internal expected durations are maintained for every mode and drive
    the transition matrix.
22. Phase 7 joins belief summaries to visible target observations by target id
    before masked set encoding. The six posterior probabilities, switch
    probability, entropy, duration, and covariance summaries enter both learned
    heads through the shared encoder. Scripted behavior family remains absent.
23. Phase 4 initializes non-dominant future-mode durations to one and the
    sampled dominant mode from the belief's reported duration. Sequence
    transitions are probabilistic and may switch at every future step.
24. Phase 4 target trajectories use the lightweight configured acceleration/
    turn modes plus bounded UNKNOWN controls and configured process noise. They
    are predictive samples, not claims about human behavioral causality.
25. A candidate command is held across the horizon. Configured command-rate
    limits are applied from neutral initial commands; execution hold and
    hysteresis state are not reconstructed from `SceneObservation`.
26. Multi-vessel dynamic cost uses the configured `maximum` or `sum`
    aggregation. The Phase 4 reference config uses the maximum per-step target
    cost plus static-obstacle cost, then discounts and sums over the horizon.
27. Common random numbers cover initial mode, mode transitions, initial target
    state, and process noise. The full sampled target trajectories are reused
    across all candidate ownship actions.
28. Phase 4 remains action-independent in its target transition model.
    Action-conditioned residual transitions are explicitly Phase 6 work.
29. Phase 5 defines the short safe set with both short-term CVaR and collision
    probability thresholds and the long safe set with the safety-IQN upper-tail
    threshold. Their intersection is exact; no weighted risk sum exists.
30. Empty-safe-set fallback minimizes the maximum of three threshold-normalized
    quantities. Task Q is used only to break configured numerical ties.
31. Normal COLREGs selection uses the lowest rule-score band inside `A_safe`,
    then scalar task Q. In emergency, normalized safety ranking replaces the
    normal rule preference.
32. Target compliance is a bounded diagnostic derived from recent observed
    heading change and responsibility. It is separate from the open-set
    maneuver belief and is not presented as a learned compliance model.
    This observed value advances the phase machine. F29 then replaces it for
    candidate ranking with a per-action Monte Carlo future-trajectory estimate.
33. The Phase 5 phase machine marks delayed expected give-way behavior as
    non-compliant only after the configured timeout. A later compliant turn can
    return the encounter to `NORMAL_MANEUVER`.
34. Give-way and stand-on rule scores are bounded ranking heuristics with every
    meaningful scale exposed in the Phase 5 `colregs` configuration. They are
    not reward terms or learned legal interpretations.
    For a stand-on ownship, the future compliance probability blends the
    stand-on ranking with the configured defensive give-way ranking; this makes
    the F29 output causally active without changing either safety cost.
35. The Phase 5 smoke uses a freshly initialized task/safety network to verify
    interfaces and control flow only. Its chosen action and safe-set membership
    are not evidence of learned safety or COLREGs performance.
36. Phase 6 candidate DCPA/TCPA and bearing features use a lightweight
    constant-velocity target probe against each candidate ownship rollout. This
    is an encounter feature calculation, not a causal model of human response.
37. The required ownship speed-command feature is represented by the configured
    longitudinal command because the discrete action grid does not contain an
    absolute speed setpoint.
38. Categorical encounter, responsibility, and phase inputs are one-hot
    encoded. Continuous normalization scales and clipping are configuration
    values; the resulting reference feature dimension is 19.
39. The residual output layer is zero-initialized, its logits are bounded by
    `bound * tanh`, and KL-to-base plus L2 weights explicitly regularize it
    toward the duration-aware transition.
40. Phase 6 never uses scripted behavior-family labels as transition targets.
    Its loss requires an explicitly supplied source mode and next mode from
    generated interaction data or another authorized dataset.
41. Common random numbers remain common variates, not identical sampled target
    trajectories: conditioned candidate probabilities map the same uniforms to
    potentially different future modes.
42. The Phase 7 reference configuration is deliberately CPU-smoke scale: four
    trajectory samples, four prediction steps, and four environment steps per
    canonical episode. It is not an experimental configuration.
43. Curriculum transitions are indexed by collected environment steps. The
    reference stages expand from one nominal target to switching and then mixed
    traffic; longer studies must configure scientifically justified boundaries.
44. Exploration is restricted to the rule-eligible safe set, then the safe set,
    and finally the already-selected minimum-violation fallback. It never draws
    from all 15 actions without safety filtering.
45. Seen/unseen partitions are behavior-generator families. The reference
    unseen partition contains `UNSEEN_TEST_BEHAVIOR`; no trajectories from that
    mechanism appear in the training partition.
46. Normal evaluation cannot construct an oracle snapshot. Oracle mode replaces
    only mode probabilities, switch probability, and mode duration with true
    simulator values; kinematic state estimation remains unchanged.
47. The smoke evaluator's trajectory ADE/FDE uses aligned one-step belief-mean
    predictions. The public metric accepts full `(batch, horizon, 2)` arrays for
    later multi-step studies.
48. Candidate risk-rank agreement requires explicit realized counterfactual
    costs. The smoke reports only the selected predicted-CVaR percentile and
    does not present it as counterfactual ranking accuracy.
49. Computation-time metrics are measured wall-clock values and are not expected
    to be bitwise deterministic even when seeded dynamics and decisions are.
50. Phase 7 checkpoints include the action-conditioned residual, but the main
    task/safety runner does not train that residual. The separate Phase 7
    collector/trainer requires a versioned explicit simulator-label dataset and
    keeps the supervised Phase 6 loss as the only authorized update boundary.
51. At environment reset, the pre-first-step simulator maneuver label is CV
    because every target command is initialized to zero. Later source/next
    labels are derived from the actually clipped acceleration/yaw command.
52. Dataset collection may inspect oracle kinematic commands only after normal
    policy decisions and only for labels. It rejects validation and unseen
    scenarios, and behavior-family identity is not encoded as a model feature.
53. Phase 7 resume serializes the exact in-progress environment, observation,
    encounter phase state, replay, and RNG states. This is intentionally a
    local trusted-checkpoint contract; it avoids discarding partial episodes or
    overshooting an environment-step research budget.
54. Relative configuration inheritance deep-merges dictionaries and replaces
    lists. The research template contains explicit scale defaults but does not
    imply that the configured budget, curriculum, or Monte Carlo count is
    scientifically justified.
55. The automatic research template refuses to begin from a randomly
    initialized action-conditioned residual. A separately trained explicit-label
    Phase 6 artifact is required for a new research run; a resume checkpoint
    already contains that residual and needs no second artifact.
56. Periodic evaluation is normal (non-oracle) evaluation. Its Python, NumPy,
    Torch, runner and trainer RNG states plus module train/eval modes are
    restored before collection continues.
57. The research template does not periodically evaluate the held-out unseen
    behavior family. Unseen-family evaluation remains an explicit final study,
    preventing repeated test-mechanism inspection during checkpoint selection.
58. The simulator body frame is port-positive transversely, whereas F11 is
    starboard-positive. The ship-domain entry point performs and documents the
    one sign conversion; physical port/starboard semantics are unchanged.
59. F14's `minimum_distance` is boundary-to-boundary static-obstacle clearance,
    and `safe_distance` is the configured safe clearance. Collision radii are
    subtracted before applying the squared proximity formula.
60. F08 DCPA/TCPA are recomputed at each future step from that step's candidate
    ownship state and a lightweight constant-velocity target probe over the
    remaining prediction horizon. This remains a prediction approximation, not
    a claim of human-response causality.
61. A zero-initialized F09 residual is treated only as exact base-transition
    recovery. Genuine action-conditioning checks use explicit simulator-label
    supervised updates; no random or hand-coded behavioral residual is used.
62. Mode-transition dataset version 2 separates the gated requested action,
    selected executed action, and actually rate-limited commands. The stored
    one-step feature contains the applied commands that generated its label.
63. Distance-sorted target slots are a serialization detail, not physical
    identity. New TMI gate architecture version 3 applies one shared per-target
    encoder and masked sum pooling. The legacy flat encoder remains available
    solely for exact checkpoint compatibility and controlled ablation.
64. The target-set encoder uses sum rather than attention pooling. This is the
    smallest Deep-Sets intervention that enforces permutation invariance and
    stays within the fixed no-attention TMI gate scope.
# Residual artifact preparation assumptions

- The user-provided residual equations used a minus glyph where the frozen F09
  specification and independent reference both use an additive bounded logit
  residual and a positive forward-KL penalty. This phase preserves the frozen
  F09 convention (`log(Pi_base) + residual` and
  `KL(Pi_action || Pi_base)`) because changing either would invalidate the
  requested 100-point mathematical audit. A network can represent either sign
  of correction, so this does not restrict learned transition adjustments.
