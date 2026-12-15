# PL-BC 本地数据

以下路径相对于 `ibfm/`。Git 仅跟踪本目录的说明文件。

## 当前目录

| 目录 | 用途 | 规模 |
| --- | --- | --- |
| `data/ibfm_teacher_270_episodes/` | Push、Carry、Kick 的 I-BFM 示范和场景文件 | 270 条轨迹，384,259 帧 |
| `data/plbc_v0_bfm0_labels/` | PL-BC 数据划分和 BFM-Zero 反演标签 | 默认反演训练集和验证集，共 240 条轨迹，330,650 帧 |
| `data/ibfm_replay_buffer1/` | 官方 Replay Buffer，可用于生成 BFM-Zero 站立与行走指令 | 本机仅有 rank 0 |

## Teacher 示范

原 90 条和 180 条示范已合并到 `ibfm_teacher_270_episodes/`，每个任务保留编号 0–89。

| 任务 | Episode | 控制帧 |
| --- | ---: | ---: |
| Push | 90 | 96,679 |
| Carry | 90 | 86,413 |
| Kick | 90 | 201,167 |
| 合计 | 270 | 384,259 |

## PL-BC 划分与反演

`scripts/prepare_plbc.py audit` 使用种子 4728 按场景分组划分轨迹。当前清单保存在 `data/plbc_v0_bfm0_labels/manifest/manifest.json`。

| 划分 | 每个任务的轨迹数 | 总轨迹数 | 控制帧 |
| --- | ---: | ---: | ---: |
| 训练 | 70 | 210 | 289,076 |
| 验证 | 10 | 30 | 41,574 |
| 测试 | 10 | 30 | 53,609 |

`scripts/prepare_plbc.py invert` 根据示范中的 `actions/q_target` 反求 BFM-Zero 的 `optimized_z`，将标签写至 `data/plbc_v0_bfm0_labels/latents/`。训练时分别用 `--manifest` 和 `--latent-dir` 指向上述清单和标签目录。默认不反演测试集。

训练输出放在 `runs/plbc_v0/` 下。清理单次实验时保留共享的划分清单和反演标签。

## 原始episode的数据契约

每个 `.h5` 对应一条独立轨迹，schema 3，控制频率50Hz（dt=0.02秒），长度可变，成功和有效失败轨迹均保留。Carry目录附带场景XML、YAML及motion等资产，不额外计为episode；合并仅更新90份robot_config.yaml的xml_path，没有改写HDF5或场景数值。

主要字段包括：

- `depth_mm[T,72,128]`：uint16毫米；0表示无效，65535为饱和值。
- `state[T,64]`、`last_action[T,29]`、`history_actor[T,372]`：本体与官方历史。
- `actions/z[T,256]`：LOGO之前的逐帧canonical z；`actions/actor_prompt[T,256]`为Teacher实际prompt，两者不可互换。
- `actions/raw_action[T,29]`：主Actor均值；`actions/current_action[T,29]`为最终执行动作变量，`actions/q_target[T,29]`为关节位置目标。
- `object_context[T,34]`、`privileged_self[T,463]`、两份policy context、世界坐标标签、真实接触和可见性。
- timestamp、phase/mode、discontinuity、终止标记及episode元数据。phase/mode的数字映射按episode读取。

PL-BC 的 Student 输入为深度图、本体状态、上一次动作和外部任务指令。冻结的 BFM-Zero Actor 还使用 `history_actor`。物体真值不进入在线策略。原始 HDF5 保持只读。

## 历史A5000数据

2026年12月7日旧审计中的 `data/object_state_v3/` 是另一批90条数据：Push 36,223帧、Carry 33,942帧、Kick 59,337帧，合计129,502帧，曾有72/9/9划分。这批数据及原划分未迁回当前4090，不能用重采270条冒充历史原版。

`object_state_g14`中的g14原指G1.4数据分析与可视化阶段；旧派生目录已清理，不再把其中split或视频路径当作当前可用资源。原审计保存在 [9830efd](https://github.com/gonepolar1-boop/LLM-BFM/blob/9830efd4d26f72161b8b4323f6f0a7bf276fee2a/Teacher_Student_Data_Audit.md)。

## Replay Buffer1

当前文件为 `data/ibfm_replay_buffer1/checkpoint/buffers/train_rank_0/buffer.hdf5`，同目录有 `config.json`，文件大小约28.21GB。`buffer1`只是本地保存编号，不表示rank 1，也不表示已下载全部8个rank。

根README中的Hugging Face下载命令默认下载完整官方数据集；读取示例只加载选定的单个rank。官方Replay Buffer与自采相机episode格式不同，不直接混作Student动作蒸馏轨迹。
