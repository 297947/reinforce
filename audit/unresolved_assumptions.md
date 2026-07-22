# Unresolved assumptions and audit boundaries — post-remediation

1. The root `formal_method_spec.md` remains the sole mathematical source.
2. The ACBR implementation, specification, tests and audit reports are mostly
   untracked relative to legacy `HEAD`; the audited object is the full working
   tree, not a reproducible commit.
3. F29 deliberately implements a configuration-driven canonical compliance
   indicator because the formal specification fixes its dependencies but not
   its exact thresholds or analytic form. It is implementation semantics, not
   a new theoretical or legal contribution.
4. C03 is an implementation stress test, not evidence of trained unseen-family
   generalization, calibration or scientific performance.
5. C04 uses 100 in-memory supervised updates on four explicit simulator-label
   records. It proves the action-conditioned path can become causally active,
   but it is not a trained research artifact and is not saved.
6. No persisted, independently validated action-conditioned residual artifact
   or ACBR research checkpoint exists in the repository.
7. C09 is a controlled near-boundary dependency test. It proves runtime wiring
   and final-action sensitivity, not that a learned policy is safe or compliant.
8. No formal large-scale training, GPU experiment, calibration run or paper
   evaluation was performed during remediation.
9. Legacy `numpy.matrix` deprecation warnings remain outside the mathematical
    remediation scope.
