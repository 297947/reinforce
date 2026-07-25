# TMI-IQN v2 正式训练计划

## 准入状态

- 架构/输入/数值测试：通过。
- 5000 场景实际仿真审计：通过。
- 零学习阈值：通过。
- 20k exact-step smoke、有限性与 checkpoint reload：通过。
- TMI / LOS / speed-magnitude 各 100k exact-step gate：通过结构准入；不视为最终科研结论。

## 正式运行

配置：`configs/formal_500k.yaml`  
方法：TMI-IQN v2，从随机初始化开始  
预算：500,000 environment transitions  
seed：2026  
评估：每 10,000 transitions，固定 50 场景、按族记录  
checkpoint：每 10,000 transitions，同时维护 `last.pt` 和 best reward/success/safety  
CPU：1 PyTorch thread、1 environment、无渲染/视频/训练期绘图

前台等价命令：

```powershell
.\.venv\Scripts\python.exe train.py --config configs\formal_500k.yaml --run-directory runs\formal_500k_tmi_seed2026
```

后台启动时 stdout/stderr 分别写入正式 run 目录。checkpoint 包含 resolved config、seed、Git commit、architecture version 2、replay version、优化器、replay、Python/NumPy/Torch RNG、场景生成器 RNG、global step 和训练 episode。

## 正式训练后验收

1. `metadata.json` 必须为 `completed` 且 `global_step=500000`。
2. 所有数值型 CSV 除明确的 unavailable response-time 外均为有限值。
3. 检查最后五个评估点与各场景族，不用最好 checkpoint 代替全曲线。
4. 单列 dangerous turn、dangerous closing、multi-target mutation、safe change、disturbance。
5. 报告 `m_q/m_omega/m/h/R/alpha` 与 maneuver trigger 对齐关系。
6. 追加 LOS 和 speed-magnitude 多 seed 对照后，才允许形成统计结论。
