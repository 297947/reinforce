# TMI-IQN v2 训练场景设计

## 原则

场景生成独立于风险方法，只使用可审计的单次原子机动，不把 TMI 风险量、策略输出或未见复合行为写入生成逻辑。所有正式训练场景必须先通过实际 `TMIEnv` 仿真验证：潜在冲突成立且至少一个 15 动作候选可解。

## 场景族与目标比例

| 场景族 | 配置比例 | 目的 |
|---|---:|---|
| `stable_single` | 0.22 | 稳定单船、CV 基准 |
| `dangerous_turn` | 0.22 | 单次向冲突方向转弯 |
| `dangerous_closing` | 0.15 | 单次加速增大 closing threat |
| `safe_change` | 0.17 | 转离、减速或停止，约束安全变化不应被当危险 |
| `multi_target_mutation` | 0.18 | 2–3 船且仅一船发生单次突变 |
| `disturbance` | 0.06 | 水流或静态障碍扰动 |

课程阶段 A/B/C 按全局环境步切换，逐步扩大位置扰动、机动幅值、目标数量与触发时间范围。`SINGLE_MANEUVER` 只在配置触发窗口施加有界 acceleration/yaw-rate，之后恢复 CV。

## 元数据

每回合 CSV 至少记录：`scenario_id`、`scenario_family`、`encounter_type`、`target_count`、`maneuver_type`、`maneuver_direction`、`maneuver_is_dangerous`、触发步/时间、幅值、初始距离/相对方位/相对速度、冲突验证、可解性和难度阶段。真实触发前后的目标 heading/speed/velocity/实际命令另写入 `scenario_events.jsonl`。

## 5000 场景审计（seed 41000）

- 接受：5000；尝试：5155；未解拒绝 150；无冲突拒绝 5。
- 场景族实际占比：stable 21.74%、dangerous turn 21.84%、dangerous closing 14.74%、safe change 17.04%、multi-target 18.62%、disturbance 6.02%。
- 原子机动：单次加速 737、单次转弯 2226、单次减速 321、单次停止 328、无机动 1388。
- 难度：A 507、B 1527、C 2966。
- 危险变化 55.2%；安全变化 17.04%；多目标突变 18.62%；冲突验证率和可解率均 100%。

复现命令：

```powershell
.\.venv\Scripts\python.exe audit_training_scenarios.py --config configs\tmi_iqn_v2.yaml --count 5000 --workers 4 --seed 41000 --output artifacts\tmi_v2\scenario_audit
.\.venv\Scripts\python.exe audit_zero_learning.py --config configs\tmi_iqn_v2.yaml --manifest artifacts\tmi_v2\scenario_audit\validated_scenarios.jsonl --output artifacts\tmi_v2\zero_learning
```

正式训练读取 `artifacts/tmi_v2/scenario_audit/validated_scenarios.jsonl`；超过 20k 的训练若 manifest 缺失会 fail fast。
