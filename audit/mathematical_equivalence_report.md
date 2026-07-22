# ACBR-SIQN mathematical equivalence audit — post-remediation

## Audit conclusion

The three deterministic remediation rounds are complete.

| Dimension | Before remediation | Current | Basis |
| --- | ---: | ---: | --- |
| Mathematical consistency | 66.7/100 | **100.0/100** | 30 PASS, 0 PARTIAL, 0 FAIL across F01–F30 |
| Runtime-path consistency | 86.7/100 | **100.0/100** | All 30 nodes have production paths; C09 isolates all major consumers |
| Causal-behavior consistency | 77.8/100 | **100.0/100** | C01–C09 all PASS |
| Unweighted overall | 77.1/100 | **100.0/100** | Mean of the three scores |

There are no remaining formula findings, blockers, or major mathematical
findings in the audited working tree.

## Evidence boundary

- Mathematical source: root `formal_method_spec.md`.
- Independent expressions: `audit_tests/reference/`; none were modified during
  remediation.
- Formula evidence: `audit/evidence/*.csv` and `formula_test_results.txt`.
- Causal evidence: `evidence/C01_C09_causal_tests.csv` and
  `integration_test_results.txt`.
- Regression result: `118 passed` on CPU.
- No formal training or saved residual artifact was produced.

## Remediation status by round

### Round 1

| Formula | Result | Numerical result |
| --- | --- | --- |
| F11 asymmetric domain | PASS | max abs/rel `0/0` |
| F12 squared dynamic risk | PASS | max abs/rel `0/0` |
| F13 stable log-sum-exp | PASS | max abs/rel `0/0` |
| F14 squared static risk | PASS | max abs/rel `0/0` |
| F19 realized one-step cost | PASS | max abs/rel `0/0`; C08 invariant error `0` |
| F21 double-mean IQN loss | PASS | reference `0.2054166663`, production `0.2054166794`, abs `1.3057e-08`, rel `6.3564e-08` |

### Round 2

| Item | Result | Evidence |
| --- | --- | --- |
| F08 | PASS | Candidate features are indexed by action and future step |
| F09 | PASS | Float32 reference max abs `9.8355e-08`, rel `5.3301e-07` |
| C04 | PASS | Matrix delta `0.0032637967`; target-mean delta `0.0013269541` |

C04 used audit-only in-memory supervised updates and did not save an artifact.

### Round 3

| Item | Result | Evidence |
| --- | --- | --- |
| F29 | PASS | Canonical references `[1,0,1]`, production `[1,0,1]`, max abs/rel `0/0` |
| F30 | PASS | Both causal chains reach the final gate and action |
| C09 | PASS | Belief `5→14`, transition `14→0`, sampler `0→14`, short `0→1`, long `0→1`, COLREGs `0→14` |

### Round 4

| Item | Result | Evidence |
| --- | --- | --- |
| F18 | PASS | Squared normalized command-change references `[0,-0.025,-0.05]`, production identical, max abs/rel `0/0` |

## Current formula classification

Full per-formula locations, shapes, expressions, numerical comparisons and
runtime paths are in `formula_traceability_matrix.md`.

- PASS: F01–F30.
- PARTIAL: none.
- FAIL: none.
- NOT TESTED at formula level: none.

## Claims supported now

- The audited production code implements F01–F30 within the stated
  numerical tolerances and documented non-specified choices.
- The complete belief, short-risk, long-risk, F29 COLREGs and lexicographic
  decision modules are connected to final action selection.
- Actual one-step safety cost is separated from predicted `G_H` and is the only
  immediate safety-IQN Bellman cost.
- CPU formula, unit, smoke and controlled causal tests pass.

## Claims not supported

- A trained/deployed action-conditioned residual model; only audit-process
  activation has been demonstrated.
- Learned collision safety, COLREGs performance, calibration, convergence or
  unseen-family generalization.
- Any paper result without a persisted checkpoint and declared experimental
  configuration, seeds, sample sizes and confidence intervals.

## Training admission

**Phase 6 residual-artifact preparation: ELIGIBLE, but not started.**

The mathematical/data-alignment blockers that previously prevented residual
training are closed. Any future residual training must use explicitly generated
or otherwise authorized transition labels and must save provenance for review.

**Action-conditioned Phase 7 formal policy training: NOT YET ADMITTED.**

The research configuration requires a persisted, independently validated
nonzero residual artifact. C04's in-memory model is intentionally discarded and
cannot satisfy that artifact requirement.

No training command was executed as part of this report refresh.
