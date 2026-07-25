# TMI-IQN v2 修改与门控报告

日期：2026-07-25  
分支：`fix/tmi-iqn-training-v2`  
状态：实现、单元测试、5000 场景审计、零学习审计、CPU 基准、20k smoke 与三组 100k gate 已完成；500k 仅在本报告门控通过后启动。

## 修复范围

1. 观测中的目标特征从 10 个运动学量扩展为“10 个运动学量 + 5 类 Phase-1 encounter one-hot + mask”。类别为 `CLEAR`、`HEAD_ON_RISK`、`OVERTAKING_RISK`、`STARBOARD_CROSSING_RISK`、`PORT_CROSSING_RISK`。`state_dimension` 由配置推导为 162，不把 history、TMI、DCPA 或 TCPA 数值泄漏进网络输入。
2. `ReturnIQN` 与 `DQNPolicy` 架构版本升为 2，旧 122 维 checkpoint 会明确报不兼容，不做部分权重加载。
3. `rho` 改为严格验证 `0 < rho < 1`；风险量 `m/c/h/R` 均保持 `[0,1]`，`alpha` 保持 `[alpha_min,1]`。
4. 训练终止条件改为精确 `max_environment_steps`，`max_episodes` 只作保护上限；评估和 checkpoint 以环境步触发。
5. checkpoint 增加训练场景生成器 RNG 状态。对修复前 checkpoint，使用 `train_episodes.csv` 的 `global_step_start/scenario_id` 回放并逐条校验后恢复。
6. 固定评估从通过审计的 manifest 按场景族均衡抽取，新增 `evaluation_by_family.csv`，避免总体成功率掩盖危险子集。

## 验证结果

- 相关回归测试：37 passed；checkpoint RNG 修复后的定向回归：15 passed。
- 5000 个场景：5000/5000 通过实际仿真冲突与可解性验证；危险变化 55.2%，安全变化 17.04%，多目标突变 18.62%。
- 零学习：随机动作成功率 0%，随机网络 3.67%，直达目标 50.6%，保持航向 48.8%。此前“未经训练约 98%”不再成立。手写反应式策略为 94%，说明总体成功率仍不是充分的学习证据。
- 20k smoke：精确 20,000 transitions、228 episodes、3,751 updates；CSV 数值有限；最终 checkpoint 成功重载；`alpha` 范围 0.1487–1.0。
- 三组 100k：每组精确 100,000 transitions、23,751 updates，单 seed 2026。

| 方法 | 后五点评估成功率 mean ± std | 碰撞率 mean ± std | 最小距离 mean ± std | 路径长度 mean ± std | 域侵入率 mean |
|---|---:|---:|---:|---:|---:|
| TMI | 0.925 ± 0.050 | 0.075 ± 0.050 | 5.506 ± 0.297 | 39.209 ± 1.646 | 0.0418 |
| LOS | 0.925 ± 0.092 | 0.075 ± 0.092 | 5.799 ± 0.787 | 41.368 ± 4.875 | 0.0498 |
| speed magnitude | 0.885 ± 0.085 | 0.115 ± 0.085 | 6.035 ± 0.883 | 40.240 ± 3.863 | 0.0619 |

TMI 的平均 `h=0.02238`、最大 `h=0.18479`、最小 `alpha=0.11661`，不是无效支路。TMI 相对速度模长消融有可解释优势；相对 LOS 的后五点成功/碰撞相同，TMI 路径更短且域侵入更低，但 LOS 最小距离和最终 100k 点更好。该结果只支持“结构门控通过，可以继续训练”，不支持“TMI 已优于 LOS”的论文结论。

## 已知限制

- 所有门控训练仅使用一个 seed 和 40 个固定评估场景；没有统计显著性结论。
- 100k 最终单点评估中 TMI 的扰动族为 42.9% 成功，LOS 为 100%；后续正式评估必须单列扰动族。
- 反应式基线仍能达到 94%，进一步验证必须依赖危险变化、多目标、扰动和创新响应，不得只报告总体成功率。
- 第一次 20k 启动和 LOS 门控曾被外层进程时限终止；均保留失败 checkpoint。LOS 在加入场景 RNG 状态修复并校验历史序列后精确恢复完成。

## 结论

**结构门控通过，允许开始独立的 500k 正式 TMI-IQN 训练；完整科研结论仍需多 seed、固定测试集和统计检验。**
