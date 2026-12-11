# Teacher–Student 数据与执行接口

本文件用于从 `9b21f4836baf9e858817b38a24e1a2ca5c8939aa` 重新开展旧版直接动作蒸馏，记录后续实现需要遵守的数据与动作契约。本提交仅整理文档，尚未移植 Student、Dataset、训练或闭环代码，也没有执行新的数据审计或实验。

## 基线与历史来源

- 开发基线：`9b21f4836baf9e858817b38a24e1a2ca5c8939aa`。
- 旧版实现参考：[`9729e00`](https://github.com/gonepolar1-boop/LLM-BFM/tree/9729e004a368628eb288519bf08eb334f794d1c3/ibfm/student)，保存在 `archive/behavior-z-bc90-20261208` 的历史中。
- 原2026年12月7日A5000完整审计见 [`9830efd` 中的原报告](https://github.com/gonepolar1-boop/LLM-BFM/blob/9830efd4d26f72161b8b4323f6f0a7bf276fee2a/Teacher_Student_Data_Audit.md)。旧机器路径、成功率、划分及运行环境属于该次历史审计，不代表当前4090资源。
- 当前4090同批任务轨迹已合并到 `data/ibfm_teacher_270_episodes/`，原90与180目录不再分别读取；来源与规模见 [数据目录说明](ibfm/data/README.md)。数据文件不随 Git 提交。

后续按 Student 模型、Dataset、BC Trainer、MuJoCo 闭环分阶段实现；每阶段只修改代码，运行由人工执行。不以恢复旧 Student 权重或旧指标为前置，不在本轮加入 DAgger、PPO 或其他蒸馏损失。

## Student 输入与特权边界

下表是旧版方案的单步输入，`B` 为batch大小。历史模型接口使用字典键 `state` 表示64维机器人本体观测。

| 输入 | Shape | 来源与含义 |
| --- | --- | --- |
| `observation["depth"]` | `[B,1,36,64]` | 预处理后的D435i深度 |
| `observation["state"]` | `[B,64]` | 当前机器人本体状态 |
| `observation["last_action"]` | `[B,29]` | 上一周期最终执行的动作变量 |
| `observation["history_actor"]` | `[B,372]` | 官方本体与动作历史 |
| `z` | `[B,256]` | LOGO之前的canonical latent，允许逐周期变化 |
| `command` | `[B,6]`或`None` | 可选的外部任务/目标指令，旧BC入口默认关闭 |
| `hidden` | `[B,256]`或`None` | 上一时刻GRU记忆；GRU内部为`[1,B,256]` |

`z`是行为条件，不是物体传感观测，也不是Teacher Actor prompt。训练直接读取原始逐帧canonical z，不使用首帧、平均值或任务one-hot替换它。Student不运行Backward、LOGO或z-to-p映射。

当前参考闭环的 `teacher_oracle_dynamic` 根据仿真真值驱动原任务控制器选择z，属于有特权上游对照。Student Actor不直接读取物体真值，不意味着完整系统已经去特权。合法传感器技能调度不在当前实现范围内。

Student不接收 `object_context`、`policy_*_context`、`privileged_self`、`object/*`、`actor_prompt`、真实接触、可见性或特权phase/mode。当前动作标签也不能作为当前帧模型输入。

可选command为任务one-hot三维加目标位移三维。启用时必须由明确的上游任务指令提供；旧代码支持在episode开始时，用已知初始位姿将世界目标编译到初始朝向坐标系。不能将每步由物体真值计算的goal−object冒充外部目标指令。第一阶段保留旧BC默认的关闭行为。

## 本体、历史与深度

64维本体状态按以下顺序排列，Dataset不重复归一化：

| 切片 | 内容 |
| --- | --- |
| `0:29` | 关节角减默认关节角，rad |
| `29:58` | 关节速度，rad/s |
| `58:61` | 机体系重力方向，世界单位向量`[0,0,-1]`逆旋转所得 |
| `61:64` | 机体系角速度乘`0.25` |

`last_action[t]`对应上一周期的 `current_action[t-1]`，包含上一周期guard的处理结果，不等于上一周期raw action。首帧由初始化决定，不保证为零。

372维历史按字段分块，每块内部最近到更早：

| 切片 | 内容 |
| --- | --- |
| `0:116` | actions，4×29 |
| `116:128` | base_ang_vel，4×3 |
| `128:244` | dof_pos，4×29 |
| `244:360` | dof_vel，4×29 |
| `360:372` | projected_gravity，4×3 |

`ActorObservation.build()`先返回已有历史，再把当前本体量和传入的上一执行动作入队。因此最新历史action比本行last_action再早一个控制周期；不能重新按四份当前93维输入拼接历史。

深度配置使用已有的 `humanoidverse/config/sensors/d435i.yaml`。处理顺序保持：

```text
uint16毫米[72,128] → float32米 → 无效0置2.5m
→ bilinear缩放[1,36,64]，align_corners=False
→ clip[0,2.5] → 除以2.5
```

65535先恢复为65.535m，参与插值后再裁剪。模型不重复处理深度，不使用RGB。相机安装参数和渲染场景沿用已有实现。

## 旧版模型参考结构

原Actor输入保持499维：`state64 + 零占位34 + last_action29 + history_actor372`。零占位在官方normalizer之前构造；Student复用对应统计量、input_filter、embed_s、embed_z和policy。

```text
Depth CNN → 128维 ──────┐
                       ├→ GRU192→256 → memory256
State64 + Action29 → 64 ┘

合法499维观测 → normalizer → embed_s → 1024维
合法499维观测 + canonical z256 → embed_z → 1024维
两路拼接 → 原Actor特征2048维

memory256 + z256 + command6 → Adapter518→2048→2048
原Actor特征 + gate × Adapter残差 → 原policy + tanh → raw_action29
```

Adapter实际包含Linear、LayerNorm、ELU和最后一个Linear，末层零初始化；gate为初始值1的可训练标量。旧BC默认完整继承并冻结Actor，normalizer保持eval固定统计量，训练感知、GRU、Adapter和gate。具体实现以旧源码为准，不将当前文档视为本分支已存在模型。

模型输出是 `raw_action[B,29]`；请求返回hidden时同时返回 `next_hidden[B,256]`。序列训练对应动作shape为 `[B,T,29]`。hidden由调用方管理：episode边界重置，相邻chunk传递并detach，z变化不触发重置。

## 数据字段与训练监督

每条HDF5为独立episode，保留时间顺序，不跨episode拼接。旧版BC主线需要：

| HDF5字段 | Shape | 用途 |
| --- | --- | --- |
| `depth_mm` | `[T,72,128]` | 处理为模型深度输入 |
| `state` | `[T,64]` | 本体输入 |
| `last_action` | `[T,29]` | 上一执行动作输入 |
| `history_actor` | `[T,372]` | 官方历史输入 |
| `actions/z` | `[T,256]` | 当帧canonical z输入 |
| `actions/raw_action` | `[T,29]` | Teacher主Actor均值监督 |

`terminated`、`truncated`、`discontinuity`及其kind属于序列管理/诊断元数据，不是网络输入。目标变化、物体重定位或强制跌倒标记不能自动成为部署时不可获得的GRU重置信号。padding不参与loss。

主损失仅为有效帧的动作MSE：`MSE(student_raw_action, teacher_raw_action)`。不将Kick混合后的 `current_action/5` 与主Actor标签混用，不增加prompt预测或物体状态重建损失。数据范围与验证协议由后续训练阶段明确，不自动套用已清理的历史72/9/9清单。

原始观测与实际Teacher策略观测不同。需要查询Teacher时，使用 `state + policy_state_context` 恢复98维state，用 `privileged_self + policy_privileged_context` 恢复497维privileged_state，并保留last_action和history_actor。Push强制contact可能只修改state，不能把两份policy context合并或用raw object_context替换。

## 动作执行与闭环时序

`raw_action`是29维tanh输出，约在`[-1,1]`内，不是绝对关节角。关节顺序、默认角、Kp/Kd、力矩限制与动作尺度必须来自原机器人配置。

```text
当前Depth/本体/上一执行动作/历史 → 当前canonical z → Student
→ raw_action → 配置中的放大和裁剪 → 原任务guard → current_action
→ q_target → PD及力矩限幅 → MuJoCo子步 → 下一控制周期
```

原配置通常乘5、裁剪到±5。位置目标为 `clip(q_default + target_scale * current_action, joint_limits)`；旧执行代码的 `target_scale = action_scale * effort_limit / Kp`，不能统一替换为0.25。Kick保留原guard，其quiet/stand动作和最终执行动作需要与主Actor输出区分。

采集的观测、z和动作使用控制前同一行索引，动作随后执行。历史A5000报告还记录过MuJoCo派生缓存与积分状态的5ms差异；本轮没有重新核验当前数据或更改仿真时序，不能将该历史结论直接推广到现有全部数据。

参考代码为旧提交中的 `student/model.py`、`dataset.py`、`train_bc.py`、`rollout.py`、`z_provider.py`及 `humanoidverse/carry_goal_sim2sim.py::ActorObservation`。后续每个阶段另行提供实际修改位置和人工执行命令。
