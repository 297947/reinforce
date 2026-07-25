# TMI-IQN v2 CPU 训练基准

测试主机：AMD64 Family 25 Model 80，6 physical / 12 logical cores，14,877,257,728 bytes RAM，PyTorch 2.5.1+cpu，MKL/OpenMP 可用，无 CUDA。

## 线程矩阵

| PyTorch threads | env steps/s | optimizer updates/s | inference ms | risk ms |
|---:|---:|---:|---:|---:|
| 1 | 278.32 | 18.37 | 1.696 | 0.562 |
| 2 | 403.20 | 15.61 | 7.898 | 0.642 |
| 3 | 319.00 | 10.45 | 3.228 | 0.605 |
| 4 | 498.98 | 4.90 | 2.773 | 0.416 |

在保持正式语义 `batch_size=64`、`train_frequency=4` 时，优化器是瓶颈，1 thread 的有效训练吞吐最高。单环境供给速度已高于训练消费速度，因此采用 `cpu_threads=1`、`num_envs=1`、`parallel_env_backend=none`。

## 工作负载矩阵结论

测试了 batch 32/64/128 与 train frequency 2/4/8。batch=32、frequency=8 的估计吞吐最高（约 207 steps/s），但会改变 batch 统计和更新/transition 比例，故仅记录，不用于正式实验。正式训练保持 batch=64、frequency=4；渲染、视频和训练期绘图关闭，评估和 checkpoint 每 10k transitions 执行。

20k 实测 wall-clock 约 240 秒（包含 3,751 次更新、两轮各 30 个固定场景评估），整体约 83.3 transitions/s。后期 replay 更新占比提高后单回合吞吐约 45–85 transitions/s。

复现命令：

```powershell
.\.venv\Scripts\python.exe benchmark_cpu_matrix.py --config configs\cpu_benchmark.yaml --repetitions 12 --output artifacts\tmi_v2\cpu_benchmark.json
```
