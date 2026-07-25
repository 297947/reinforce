# Visualization improvement plan

## Completed in this task

* preserve `env_visualizer.py` as the legacy baseline;
* establish a versioned read-only trace schema and recorder;
* centralize visual semantics and export metadata;
* add runtime, diagnostic, paper, and frame-rendering layers;
* add tests for oracle isolation, ordering, round trips, and figure rendering.

## Next safe increments

1. Add an explicit callback in the Phase 7 evaluator to record the already
   computed `Phase5Decision` and `StepResult`.
2. Extend the trace payload with candidate rollout geometries when the formal
   evaluator exposes them, without changing the rollout path.
3. Add a dedicated COLREGs/action-alignment panel and CLI validation report.
4. Add optional MP4/GIF encoding only from deterministic archived frames.

No training, checkpoint, residual artifact, frozen manifest, formal config, or
algorithm threshold is changed by this visualization work.
