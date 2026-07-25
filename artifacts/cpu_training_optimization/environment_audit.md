# CPU training environment audit

Status: **PASS (read-only audit)**

## Runtime

- Python: 3.10.1
- PyTorch: 1.12.0+cpu
- CUDA: unavailable
- OS: Windows 10 10.0.22000-SP0
- Logical CPUs reported by Python: 12
- PyTorch intra-op threads: 6
- PyTorch inter-op threads: 6
- Formal run observed: two `python.exe` processes for `run_phase7_experiment.py`; neither was stopped.

The two formal processes are an external-state constraint. No source file, formal config, checkpoint, or formal output directory was modified during this task.

## Benchmark contract

The reproducible short benchmark uses:

- config: `config/acbr_siqn/phase7_training_evaluation.json`;
- device: CPU;
- seed: 71;
- four environment steps;
- one optimizer update;
- existing `scripts/profile_phase_b.py` observational wrappers only;
- output: `artifacts/cpu_training_optimization/baseline_profile`.

The benchmark is intentionally a smoke-scale baseline, not a convergence or scientific result. A longer 100/500-step benchmark should be run after the formal process is stopped or moved to an isolated machine.

## Threading note

The current runtime already reports six intra-op and six inter-op threads. A thread-count sweep was not run while the formal process was active because it would contend with the live experiment and would not provide a clean comparison.
