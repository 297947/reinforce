# CPU-only training and profiling

Implemented CPU measures include configurable PyTorch thread counts, float32,
inference mode, vectorized multi-target TMI risk, preallocated contiguous
replay, batched tensor conversion, cached action midpoint grid, warmup plus
configurable training frequency/gradient steps, buffered CSV, interval
checkpoints/plots and disabled training rendering.

```powershell
.\.venv\Scripts\python.exe benchmark_cpu.py --config configs\cpu_fast.yaml --repetitions 20 --output reports\cpu_benchmark.json
```

The implementation machine's 10-repetition check measured about 653 environment
steps/s, 61 optimizer updates/s, 1.22 ms action inference, 0.47 ms TMI risk,
0.36 ms buffered logging per row and 1.43 s for a 300 dpi PNG+PDF render. These
are machine-specific engineering measurements, not policy performance; the
render cost explains why training rendering remains off.

The verified PyTorch build uses MKL, MKL-DNN, OpenMP and AVX2. `torch.compile`,
multiprocessing and CPU half precision are disabled by default. Optional
parallelism must demonstrate a same-machine speedup and safe Windows process
behavior before use.
