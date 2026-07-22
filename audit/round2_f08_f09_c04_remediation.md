# Round 2 formal remediation: F08, F09, C04

This report supplements, rather than rewrites, the original independent audit.
The mathematical reference expressions under `audit_tests/reference/` were not
modified.

## F08

Status: **PASS**.

Production now builds `(target, candidate action, prediction step)` feature
sequences. DCPA, TCPA, relative bearing, encounter type, responsibility, and
phase are recomputed from the candidate ownship state at every step. Evidence
is recorded in `evidence/F08_step_features.csv`.

## F09

Status: **PASS**.

The production expression remains destination-row softmax of
`log(base transition) + bounded residual`. Against the unchanged independent
reference, maximum absolute error is `9.83551435851382e-08` and maximum
relative error is `5.330063551445034e-07`. Future-mode sampling now consumes
the matching step-indexed feature. Zero initialization continues to recover the
base model and is not counted as active conditioning.

Dataset schema version 2 records requested action, executed selected action,
and applied rate-limited commands separately. Candidate features used for the
one-step label contain the applied commands.

## C04

Status: **PASS**.

The audit performed 100 in-memory supervised optimizer updates using four
explicit train-partition simulator-label records (seed 71). No artifact was saved. Four candidate
actions used identical common random numbers. Observed maximum conditioned
matrix difference was `0.003263796679675579`; sampled target-trajectory mean
difference was `0.001326954106550815`.

These values demonstrate causal propagation through feature sequence,
conditioned transition probabilities, categorical mode sampling, and target
trajectory rollout. They are implementation evidence only and are not a
trained-policy or behavioral-generalization result.
