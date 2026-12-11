# I-BFM 本地共享数据

以下路径相对于 `ibfm/`，数据文件不随Git提交。当前4090资源的来源与规模依据已有资源清单整理；本次只合并同批数据目录并修改说明，没有重新采集或运行训练/仿真。

## 当前目录

| 目录 | 内容 | Episode/标签数 | 控制帧 |
| --- | --- | ---: | ---: |
| `data/ibfm_teacher_270_episodes/` | 4090重采的Push、Carry、Kick任务轨迹 | 270 | 384,259 |
| `data/ibfm_teacher_behavior_90_episodes/` | Push场景下的额外行为轨迹 | 90 | 135,000 |
| `data/ibfm_goal_reference_3_episodes/` | Goal Inference评价参考，不混入训练 | 3 | 9,000 |
| `data/ibfm_teacher_counterfactual_270_k4/` | 270条任务轨迹的K=4反事实标签 | 270组标签 | — |
| `data/ibfm_teacher_counterfactual_360_k4/` | 270任务+90行为轨迹的K=4反事实标签 | 360组标签 | — |
| `data/ibfm_replay_buffer1/` | 已下载的官方Replay Buffer，独立于自采轨迹 | 当前仅rank 0 | — |

原 `ibfm_teacher_90_episodes` 与 `ibfm_teacher_180_episodes` 是同一批4090数据的每任务前30条和后60条，现合并到270目录。每任务编号0–89保持不变，未复制一份新数据，也不是A5000数据恢复。原目录不保留为别名，避免重复读取。

| 任务 | Episode | 控制帧 |
| --- | ---: | ---: |
| Push | 90 | 96,679 |
| Carry | 90 | 86,413 |
| Kick | 90 | 201,167 |
| 合计 | 270 | 384,259 |

行为90条全部保存在 `push_box/`，因为复用了Push场景和launcher；按 `behavior_family` 区分locomotion、recovery、switching，各30条、每条1500控制步。Recovery包含计划注入的倒地姿态，不等同于自然碰撞恢复。

270条任务与90条行为合计360条、519,259帧。反事实目录只扩展z/动作标签，不增加物理轨迹；目录中的 `z_bank.h5` 不计作episode。CF270与CF360使用不同的latent bank和生成清单，不能将两套标签直接合并为同一子集。行为、评价参考、反事实标签和官方Replay各自保留用途，是否用于实验由对应阶段决定。

## 原始episode的数据契约

每个 `.h5` 对应一条独立轨迹，schema 3，控制频率50Hz（dt=0.02秒），长度可变，成功和有效失败轨迹均保留。Carry目录附带场景XML、YAML及motion等资产，不额外计为episode；合并仅更新90份robot_config.yaml的xml_path，没有改写HDF5或场景数值。

主要字段包括：

- `depth_mm[T,72,128]`：uint16毫米；0表示无效，65535为饱和值。
- `state[T,64]`、`last_action[T,29]`、`history_actor[T,372]`：本体与官方历史。
- `actions/z[T,256]`：LOGO之前的逐帧canonical z；`actions/actor_prompt[T,256]`为Teacher实际prompt，两者不可互换。
- `actions/raw_action[T,29]`：主Actor均值；`actions/current_action[T,29]`为最终执行动作变量，`actions/q_target[T,29]`为关节位置目标。
- `object_context[T,34]`、`privileged_self[T,463]`、两份policy context、世界坐标标签、真实接触和可见性。
- timestamp、phase/mode、discontinuity、终止标记及episode元数据。phase/mode的数字映射按episode读取。

这些存储字段不等于Student输入列表；实际输入、历史排列和动作监督见 [Teacher–Student接口说明](../../Teacher_Student_Data_Audit.md)。原始HDF5不得为了适配加载器而改写。

## 历史A5000数据

2026年12月7日旧审计中的 `data/object_state_v3/` 是另一批90条数据：Push 36,223帧、Carry 33,942帧、Kick 59,337帧，合计129,502帧，曾有72/9/9划分。这批数据及原划分未迁回当前4090，不能用重采270条冒充历史原版。

`object_state_g14`中的g14原指G1.4数据分析与可视化阶段；旧派生目录已清理，不再把其中split或视频路径当作当前可用资源。原审计保存在 [9830efd](https://github.com/gonepolar1-boop/LLM-BFM/blob/9830efd4d26f72161b8b4323f6f0a7bf276fee2a/Teacher_Student_Data_Audit.md)。

## Replay Buffer1

当前文件为 `data/ibfm_replay_buffer1/checkpoint/buffers/train_rank_0/buffer.hdf5`，同目录有 `config.json`，文件大小约28.21GB。`buffer1`只是本地保存编号，不表示rank 1，也不表示已下载全部8个rank。

根README中的Hugging Face下载命令默认下载完整官方数据集；读取示例只加载选定的单个rank。官方Replay Buffer与自采相机episode格式不同，不直接混作Student动作蒸馏轨迹。

新增采集使用独立输出目录，不向固定的现有数据追加覆盖。原manifest中的旧绝对路径用于记录来源，使用数据时显式传入当前目录；本次不恢复或新增回放脚本。
