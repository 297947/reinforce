# Phase B curriculum audit

Status: engineering diagnosis only; no training was run by this audit.

## Resolved configuration

Source: `pilot_results/phase_b_formal_seed101/resolved_config.json`.

The schedule is selected by global `environment_steps` in
`acbr_siqn/training/curriculum.py`, via `stage_for_step`, not by optimizer
step or episode count.

| Stage | Start environment step | Targets | Behavior families |
|---|---:|---:|---|
| `single_nominal` | 0 | 1 | CV, CA_POSITIVE, CA_NEGATIVE, CT_LEFT, CT_RIGHT |
| `mode_switch` | 100000 | 2 | CV, SUDDEN_SWITCH, DELAYED_COMPLIANCE |
| `mixed_traffic` | 300000 | 4 | CV, CA_POSITIVE, CA_NEGATIVE, CT_LEFT, CT_RIGHT, COLREGS_COMPLIANT, DELAYED_COMPLIANCE, SUDDEN_SWITCH |

At 20,000 environment steps the actual stage is therefore `single_nominal`.
The 100,000 and 300,000 boundaries exist in code/configuration, but were not
reached by this run. This explains why the 20k checkpoint cannot support a
claim about mode-switch or mixed-traffic training coverage.

## Resume semantics

`Phase7TrainingRunner.load()` restores `environment_steps` from the checkpoint,
then checks that the saved curriculum stage matches the stage derived from that
step. The 20k checkpoint stores `environment_steps=20000` and
`active_curriculum_stage=single_nominal`; it does not restart curriculum at
step zero.

The checkpoint stores the complete curriculum-relevant environment state and
RNG state. The saved environment is mid-episode (`resume_at_episode_boundary`
is false), so a resume continues the saved simulator state rather than forcing
a new episode boundary.

Conclusion: no curriculum implementation error was found in this audit.
