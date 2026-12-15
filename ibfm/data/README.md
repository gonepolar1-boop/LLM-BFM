# I-BFM Student 蒸馏数据

路径相对于 `ibfm/`。本实验区只使用 `data/ibfm_teacher_270_episodes/`，Git 仅跟踪本说明。

## Teacher 示范

4090 上采集的前 90 条和后 180 条轨迹已合并。每个任务保留 `episode_000000.h5` 到 `episode_000089.h5`。BC 和细粒度 DAgger 使用全部 270 条，保留有效失败轨迹。闭环验证与测试使用独立场景。

| 任务目录 | 轨迹数 | 控制帧 |
| --- | ---: | ---: |
| `push_box/` | 90 | 96,679 |
| `carry_box/` | 90 | 86,413 |
| `kick_box/` | 90 | 201,167 |
| 合计 | 270 | 384,259 |

每个 HDF5 文件存放一条完整轨迹，使用 schema 3，控制频率 50 Hz。Carry 的 `scenes/` 保存配套 XML、YAML 和动作缓存。移动目录时只需更新场景配置中的 XML 与网格路径，保留原始 HDF5。

## 观测与动作

- `depth_mm[T,72,128]` 为 uint16 毫米深度，0 表示无效，65535 表示饱和。
- `state[T,64]`、`last_action[T,29]` 和 `history_actor[T,372]` 保存本体、上一周期执行动作和官方历史。
- `actions/z[T,256]` 为 LOGO 前的逐帧 canonical z。Student 使用该字段，`actions/actor_prompt` 仅记录 Teacher 的实际 prompt。
- `actions/raw_action[T,29]` 为 Teacher 主动作监督，`actions/current_action` 为控制器处理后的执行动作，`actions/q_target` 为关节目标。
- 原始物体状态、特权观测、接触和阶段标签仅供分析。每条轨迹使用自己的 phase、mode 映射。

## 实验目录

`runs/student_bc_dagger_v1/` 保存 BC100、经典 Exp01 和上一轮细粒度 DAgger。新实验写入 `runs/student_dagger_fine_v2/`，各组分别保存采集数据、权重、验证和测试结果。历史记录中的原路径仅用于追溯来源。

PL-BC 使用的 `data/plbc_v0_bfm0_labels/` 和官方 `data/ibfm_replay_buffer1/` 留在各自使用它们的工作区。蒸馏训练不依赖这些目录，也不需要额外的行为轨迹或反事实标签。
