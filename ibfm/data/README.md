# I-BFM 共享数据

## 目录说明

以下目录路径相对于 `ibfm/`。

| 当前目录 | 原目录名 | 内容 |
| --- | --- | --- |
| `data/ibfm_teacher_90_episodes/` | `data/object_state_v3/` | 已采集的90条 I-BFM Teacher轨迹，HDF5 schema 3 |
| `data/ibfm_replay_buffer1/` | `runs/ibfm_166560m_replay/` | 已下载的 I-BFM replay buffer1，与90条自采轨迹独立 |

旧名 `g14` 原指G1.4“数据分析与可视化”阶段；该派生分析目录已清理。

## 90条轨迹由什么组成

| 任务目录 | Episode数 | 控制帧数 |
| --- | ---: | ---: |
| `push_box/` | 30 | 36,223 |
| `carry_box/` | 30 | 33,942 |
| `kick_box/` | 30 | 59,337 |
| 合计 | 90 | 129,502 |

每个episode一个 `.h5`，控制频率50Hz（dt=0.02秒），轨迹长度不固定，成功与失败样本均保留。Carry目录另含场景XML、YAML及motion等资产，不额外计作episode。

每帧主要保存：

- D435i深度 `depth_mm[72,128]`：uint16毫米，0表示无效值。
- 机器人状态 `state[64]`、上一执行动作 `last_action[29]`、原历史观测 `history_actor[372]`。
- 物体/机器人仿真标签：`object_context[34]`、`privileged_self[463]`、实际policy context、世界坐标状态、真实接触和可见性等。
- Teacher输出：`actions/z[256]`、`actions/actor_prompt[256]`、主Actor `raw_action[29]`、最终 `current_action[29]` 和关节目标 `q_target[29]`。
- 时间戳、phase/mode、discontinuity、终止标记及episode元数据。观测与主Actor动作按控制前时刻对齐；raw_action不是绝对关节位置。

旧统计、视频、日志和72/9/9划分清单已清理；后续训练划分以具体实验配置为准。原HDF5保留采集时的元数据，回放脚本已按当前episode位置重定位Carry场景。需要重新回放时，默认输出到 `runs/ibfm_teacher_90_replay/three_view/`，不写入原始数据目录。

## Replay buffer1

实际文件保持原内部布局：
`data/ibfm_replay_buffer1/checkpoint/buffers/train_rank_0/buffer.hdf5`，同目录有 `config.json`，约28.21GB。
`buffer1`只是本机保存这份下载数据的编号，不表示官方rank 1；当前保存的是 `train_rank_0`，不是全部rank的数据。

新增采集请用 `UFO_DATASET_ROOT` 指定独立输出目录，避免向固定的90条原始数据追加样本。
