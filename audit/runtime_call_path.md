# Runtime call-path audit — post-remediation

## Audited object

The complete working tree on `fix/formal-conformance` is the audited object.
Most ACBR files remain untracked relative to legacy `HEAD`, so commit-level
provenance is not yet available.

## Online decision path

```text
ACBREnv observation/history
  -> OpenSetManeuverFilter
  -> belief summary
  -> CandidateOwnshipRollout for 15 actions
  -> step-indexed CandidateEncounterFeatureBuilder
  -> duration-aware + action-conditioned future transition
  -> TargetTrajectorySampler
  -> dynamic/static per-target costs
  -> stable multi-target logsumexp
  -> G_H(a), short CVaR, collision probability
  -> A_H

shared scene encoder
  -> SafetyCostIQN upper-tail risk
  -> A_L

A_H ∩ A_L
  -> per-action F29 candidate compliance
  -> COLREGs rule-preferred subset
  -> scalar task-Q selection
  -> selected action
```

The parallel realized-cost path is:

```text
executed post-step state
  -> asymmetric domain/collision/CPA actual cost
  -> replay
  -> safety-IQN update
  -> long-term risk on later decisions
```

## Runtime mutation evidence

| Node | Evidence | Status |
| --- | --- | --- |
| Belief posterior | C01 and C09 change risk/ranking/final action | ACTIVE |
| Step-indexed candidate features | F08 CSV varies by action and future step | ACTIVE |
| Action-conditioned transition | C04 matrix difference `0.0032637967` after audit-only supervised updates | ACTIVE WHEN NONZERO MODEL IS SUPPLIED |
| Target trajectory samples | C04 changes distribution; C09 changes final action | ACTIVE |
| Short-term risk | C09 `0→1` final action intervention | ACTIVE |
| Safety-IQN long risk | C09 `0→1` final action intervention | ACTIVE |
| F29 candidate compliance | Per-action sampled estimates copied into candidate rule contexts and score | ACTIVE |
| COLREGs score | C09 `0→14` final action intervention | ACTIVE |
| Task Q | C09 `0→14` final action intervention | ACTIVE |

## Dataset alignment

Residual dataset schema version 2 stores requested action, executed selected
action, applied longitudinal command and applied yaw-rate command separately.
One-step features use the commands actually applied by hold/rate-limit logic.
The audit still observes request `0` and executed neutral `7` at reset, but the
record now preserves that distinction rather than mislabelling it.

## Artifact boundary

The repository contains no persisted, independently validated
action-conditioned residual artifact. C04's nonzero model exists only in the
audit process and is discarded afterward. Therefore runtime wiring is proven,
but an action-conditioned Phase 7 research run must first receive an authorized
and validated artifact.

## Runtime-path score

All 30 specified formula nodes have a concrete production call path. Controlled
tests establish downstream effects for every major decision module:

```text
30 / 30 = 100.0 / 100
```
