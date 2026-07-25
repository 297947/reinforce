# Phase B checkpoint resume integrity report

Checkpoint: `pilot_results/phase_b_formal_seed101/checkpoints/step_000020000.pt`

Checkpoint identifier: `sha256:5f7cf828e404a6c5f5ca6ef69c5d6fe148287189715cd2e55b35cf10034eedf4`

## Saved state audit

Present and restored by the Phase 7 loader:

- task policy and target policy state dictionaries;
- main optimizer state;
- safety/task auxiliary optimizer states;
- action-conditioned transition residual state;
- replay buffer, including version, capacity, batch size, transitions, and RNG;
- global environment step (`20000`);
- optimizer step (`9888`);
- active curriculum stage (`single_nominal`);
- environment object, observation, and encounter phase state;
- runner/trainer/Python/NumPy/Torch RNG states;
- normalization statistics (`identity`);
- resolved configuration, architecture/schema versions, random seed, and git commit.

The checkpoint format and replay-buffer versions are checked before loading.
The resolved configuration must match exactly, and the curriculum stage is
cross-checked against the restored global environment step. These checks make
silent step-zero curriculum restart unlikely.

## Limitations

The checkpoint is mid-episode, so exact continuation depends on preserving the
serialized environment object, which this format does. The formal run itself
performed no evaluations during training (`evaluation_interval_steps=1000000`,
`evaluation_at_start=false`); evaluation evidence is a separate post-run
artifact, not an in-training validation curve.

Conclusion: no resume implementation error was found. The main limitation is
training coverage and absence of intermediate evaluation, not missing resume
state.
