# Target-set permutation audit and bounded encoder intervention

## Decision

The flat target-slot encoder is a reproducible observation-to-policy defect in
the randomized multi-target gate. It is replaced, for the new intervention
only, by a shared per-target encoder followed by masked sum pooling. The
intervention is not yet a performance result and does not authorize 500k
training.

The legacy `flat` encoder remains available and existing architecture-version-2
checkpoints remain loadable. New target-set models use architecture version 3.

## Why this intervention is justified

`ObservationBuilder` sorts visible vessels by current distance. Consequently,
two vessels can exchange padded slots even though target identity, kinematics,
EMA state, TMI risk and the physical scene remain valid. The version-2 IQN
concatenates those slots and processes them with an ordinary MLP, so it has no
architectural reason to return the same output after an irrelevant target-row
permutation.

This is the exact set-input failure described by:

- Zaheer et al., [Deep Sets](https://papers.nips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html),
  NeurIPS 2017. The paper characterizes permutation-invariant set functions
  and motivates shared element transforms followed by invariant aggregation.
- Liu et al.,
  [Permutation Invariant Critic for Multi-Agent Deep Reinforcement Learning](https://proceedings.mlr.press/v100/liu20a.html),
  CoRL 2020. It explicitly identifies concatenated agent observations as
  order-sensitive even when the environment is unchanged.
- Bellemare et al.,
  [Increasing the Action Gap](https://ojs.aaai.org/index.php/AAAI/article/view/10303),
  AAAI 2016. Small action gaps make greedy policies vulnerable to approximation
  and estimation errors. That mechanism is directly relevant because the
  measured slot-induced Q perturbation is much larger than the top-two gap.

IQN itself supports risk-distorted action evaluation but does not provide
permutation invariance or collision guarantees; see Dabney et al.,
[Implicit Quantile Networks](https://proceedings.mlr.press/v80/dabney18a.html),
ICML 2018.

The rejected fixed hold/hysteresis intervention is not revived. Work on action
persistence treats control frequency as a state-dependent or selected design
quantity rather than evidence for a direction-specific hard-coded rule; see
Lakshminarayanan et al.,
[Dynamic Action Repetition](https://ojs.aaai.org/index.php/AAAI/article/view/10918),
AAAI 2017, and Metelli et al.,
[Control Frequency Adaptation via Action Persistence](https://proceedings.mlr.press/v119/metelli20a.html),
ICML 2020.

## Frozen version-2 diagnostic

Command:

```powershell
.\.venv\Scripts\python.exe diagnose_target_permutation.py `
  runs\multitarget_training_gate\gate_100k\tmi_iqn\checkpoints\last.pt `
  runs\multitarget_action_stability_gate\seed2027\tmi_iqn\checkpoints\last.pt `
  runs\multitarget_action_stability_gate\seed2028\tmi_iqn\checkpoints\last.pt `
  --episodes-per-family 50 `
  --cpu-threads 3 `
  --output runs\multitarget_deepsets_gate\permutation_audit.json
```

Only the aligned `targets`, `target_history`, `encounters`, and
`belief_summaries` row order is reversed. Ownship state, all target values,
TMI risk, alpha, physical evolution and the action actually applied to the
environment remain unchanged.

| Training seed | Compared steps | Greedy action changes | Rate | Median max Q delta | Median top-2 gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | 4,783 | 1,950 | 40.77% | 2.436 | 0.152 |
| 2027 | 5,296 | 2,182 | 41.20% | 1.592 | 0.094 |
| 2028 | 5,121 | 1,639 | 32.01% | 2.112 | 0.164 |

Handoff action-change rates are 41.47%, 43.79%, and 35.10%, respectively.
The median irrelevant-slot Q perturbation is approximately 13-17 times the
median top-two action gap. This is sufficient to reject the flat target
concatenation as the active multi-target policy interface.

## Implemented intervention

For every visible target:

```text
16 encoded slot values
-> remove the padding mask from physical features
-> shared two-layer MLP phi
-> multiply by mask
-> sum over targets
-> concatenate with the unchanged ownship/goal/current/static block
-> shared scene MLP
-> unchanged IQN quantile encoder and value head
```

The same scene encoder option is used by TMI-IQN, LOS-IQN, speed-magnitude IQN,
and DQN. No method receives privileged inputs.

Unchanged components include:

- target EMA and identity tracking;
- `m^q`, `m^omega`, `m`, `c`, `h`, `R_i`, `max_i R_i`, and alpha;
- all 15 actions and vessel dynamics;
- reward and safety-cost definitions;
- complete-distribution Double-IQN training;
- scenario admission, distribution, seeds, and evaluation suites.

The target-set IQN has 61,135 parameters versus 64,143 for the flat IQN
(-4.7%). A bounded CPU probe measured about 1.83 ms versus 1.43 ms per action
inference. These are implementation measurements, not scientific performance
results.

## 20k smoke and post-training invariant

The from-scratch development smoke is stored at:

```text
runs/multitarget_deepsets_gate/smoke_20k_tmi_seed2026
```

It stopped at exactly 20,000 environment steps with 202 episodes and 3,751
updates. Core episode values and update loss, TD error, and gradient norm are
finite. Both required multi-target families were sampled. The two 30-episode
fixed evaluations had 46.7% and 53.3% collision, so this smoke establishes
execution only and is not evidence of improved safety.

The architecture-version-3 checkpoint was then audited on 2,998 multi-target
steps:

| Metric | Result |
| --- | ---: |
| greedy action changes after row reversal | 0 / 2,998 |
| action-change rate | 0.0% |
| median maximum absolute Q delta | 0.0 |
| 95th-percentile maximum absolute Q delta | `4.77e-7` |

The implementation therefore removes the measured non-physical dependence
within floating-point tolerance.

## Gate status and next experiment

Current status is **implemented, unit-tested, CPU-smoke-tested, and invariant-
audited; not performance-validated**.

The next bounded experiment is one from-scratch 100k TMI-IQN seed-2026 run
using the unchanged validated scenario pool. It must be evaluated on the same
298 ranking and 226 handoff valid-and-solvable seeds before running the matched
LOS and speed-magnitude controls. A new 500k run remains prohibited.
