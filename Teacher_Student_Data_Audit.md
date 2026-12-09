# Teacher–Student 数据与执行接口审计

审计日期：2026-12-07（北京时间）。范围仅为冻结 I-BFM 的直接动作蒸馏：先离线 BC，再按闭环表现决定是否需要 DAgger。本报告不选择 Student 网络，不实现训练，不涉及状态重建、FB 表示蒸馏或 RL 后训练。

本轮只读取 HDF5、配置和源码，未运行 Teacher 推理、训练或重新采集。此前已授权的三视图回放是独立可视化任务。

## 0. 普通分支工作方式与审计来源

| 项目 | 实际值 |
|---|---|
| 蒸馏分支 | teacher-student-distillation |
| 蒸馏基点及审计时 HEAD | 9b21f4836baf9e858817b38a24e1a2ca5c8939aa |
| 工作目录（普通分支） | /home/nuaa/zbz/I-BFM-Code |
| 蒸馏项目目录 | /home/nuaa/zbz/I-BFM-Code/ibfm |
| main 与蒸馏分支 | 在同一目录切换；当前为 teacher-student-distillation |
| 审计时 main HEAD | 721c80c00c0976fc910cf51fe58836a53290e8fd，另有原有未提交改动 |
| 原数据来源 | /home/nuaa/zbz/I-BFM-Code/ibfm/data/object_state_v3 |
| 数据目录 | /home/nuaa/zbz/I-BFM-Code/ibfm/data/object_state_v3 |
| 分析结果及视频目录 | /home/nuaa/zbz/I-BFM-Code/ibfm/data/object_state_g14 |
| Python 环境 | /home/nuaa/zbz/I-BFM-Code/ibfm/.venv |

按用户要求，已取消额外 worktree，统一在原目录使用普通分支。main 保持在基点9b21；teacher-student-distillation 从该基点继续，未合并状态重建实验源码。本地仅保留 main、teacher-student-distillation 和 archive/object-state-reconstruction-20261207 三个分支。

原 G1.4 的 analyze_object_state.py 和 visualize_object_state.py 已原样纳入状态重建归档分支的960366a提交，文件SHA256与整理前一致。test.py 保留在当前工作目录，未提交。三个文件完成安置并核对后，临时 stash 已删除，当前 stash 为空。

报告、回放脚本和全部可视化产物已迁回本目录。90条原始HDF5、Teacher权重和原有Python环境保留；额外目录的重复副本已核对，迁回其独有产物后移除。视频SHA256保持3055b2fae1c67e3229f97d38411bb0ba8df5b7794b6b7dfca7920a6cd211e296。

**schema 3 数据由此前采集工作树生成，不能假定基点9b21已经包含全部后续采集实现。** 本报告以真实数据及审计时实际 producer 为依据。下文“producer”路径相对于原项目 /home/nuaa/zbz/I-BFM-Code/ibfm，仅标识审计时的源码位置；main 回退后，不应将当前目录中的基点源码视为完整 producer 快照。审计时的读取哈希见附录 C。

## 1. 需要先确认的结论

1. 共90条有效 episode、129,502帧，三任务各30条，已有72/9/9条 train/val/test 划分。
2. 所有文件有相同的31个 dataset、70个根属性，只有首维 T 不同。
3. actions/raw_action 是29维归一化主 Actor 均值，不是绝对关节角；绝对位置目标是 actions/q_target。
4. 执行链为：主输出 → 乘5和裁剪 → 可选动作混合 → 逐关节尺度及位置限位 → PD → 力矩限幅。有效位置尺度不是统一0.25。
5. Kick 有11,610/59,337帧（约19.57%）在主 Actor 后改变动作，必须区分主 Actor 监督与完整执行行为监督。
6. Depth、观测和动作按50 Hz一一记录；但现有 MuJoCo 派生缓存与已积分 qpos 之间存在一个5 ms子步偏差。
7. 任务身份来自 attrs.task／路径。Object Context 的 task indicator 在三任务中都为1，不区分任务。
8. z、Actor prompt p、物体真值、policy context、phase/mode 不可作为本轮 Student 输入。外部 goal_position 与依赖箱体真值的 goal−object 不是同一种信息。

## 2. 数据集结构

~~~text
ibfm/data/
├── object_state_v3/
│   ├── push_box/episode_000000.h5 ... episode_000029.h5
│   ├── carry_box/
│   │   ├── episode_000000.h5 ... episode_000029.h5
│   │   └── scenes/episode_<index>_<原进程号>/
│   │       ├── robot_config.yaml
│   │       ├── g1_random_height_supports.xml
│   │       └── scene.json
│   └── kick_box/episode_000000.h5 ... episode_000029.h5
└── object_state_g14/
    ├── summary.json / split.json
    ├── train.txt / val.txt / test.txt
    ├── *.csv / *.png / 已有 Dashboard MP4
    └── three_view/                  # 全量三视图回放输出
~~~

一个 HDF5 对应一条独立轨迹，文件内各 dataset 第一维共享同一行索引。不能把相邻文件接成连续物理历史。

| 任务 | 有效episode | 帧数 | 每条 T 范围 | 按 T×0.02s 累计时长 |
|---|---:|---:|---:|---:|
| Push | 30 | 36,223 | 668–3000 | 724.46 s |
| Carry | 30 | 33,942 | 488–3000 | 678.84 s |
| Kick | 30 | 59,337 | 821–3000 | 1186.74 s |
| 总计 | 90 | 129,502 | 488–3000 | 2590.04 s，43分10.04秒 |

HDF5 合计1,763,276,531 bytes，约1.763 GB；不含视频、场景、Teacher权重或环境。

## 3. 完整 dataset 字段表

T 为对应文件的 attrs.num_steps。所有90个文件的字段、尾维及 dtype 已交叉核对一致。每条 episode 的具体 T 见附录 A，因此下表覆盖任意文件的完整 shape。

| HDF5 dataset 路径 | 完整 shape | dtype | 含义 |
|---|---|---|---|
| `actions/actor_prompt` | `[T, 256]` | `float32` | 主 Actor 实际接收的 LOGO prompt p；含特权信息，仅供 Teacher 溯源 |
| `actions/current_action` | `[T, 29]` | `float32` | 缩放、裁剪及任务动作混合后的最终执行指令 u，无量纲 |
| `actions/q_target` | `[T, 29]` | `float32` | 最终 PD 关节位置目标，rad |
| `actions/raw_action` | `[T, 29]` | `float32` | 主 Actor 的确定性均值输出 a_raw，尚未乘5或做任务动作混合 |
| `actions/z` | `[T, 256]` | `float32` | 当步 canonical latent z；不是合法 Student 传感输入 |
| `depth_mm` | `[T, 72, 128]` | `uint16` | D435i 原始米制深度编码为毫米；0无效，65535为饱和值 |
| `discontinuity` | `[T]` | `uint8` | 当前行存在非连续事件标记 |
| `discontinuity_kind` | `[T]` | `uint8` | 事件位掩码：1目标改变、2箱子重定位、4强制跌倒 |
| `goal_position` | `[T, 3]` | `float64` | 已下达目标的世界坐标 XYZ，m |
| `history_actor` | `[T, 372]` | `float32` | 官方4步本体/历史执行指令，按特征分块 |
| `image_occupancy` | `[T]` | `float64` | 箱子像素数 / 整张深度图像素数 |
| `last_action` | `[T, 29]` | `float32` | 上一控制周期最终执行的 current_action；不是上一 raw_action |
| `mode` | `[T]` | `int16` | 本 episode 内编码的控制模式 ID |
| `object/angular_velocity` | `[T, 3]` | `float64` | 箱体世界坐标角速度，rad/s |
| `object/linear_velocity` | `[T, 3]` | `float64` | 箱体世界坐标线速度，m/s |
| `object/position` | `[T, 3]` | `float64` | 箱体 free-joint/body 原点的世界坐标位置，m |
| `object/quaternion` | `[T, 4]` | `float64` | 箱体世界坐标姿态，WXYZ |
| `object_context` | `[T, 34]` | `float32` | 原始观测中的34维物体上下文，含真值 |
| `phase` | `[T]` | `int16` | 本 episode 内编码的任务阶段 ID |
| `physical_contact` | `[T, 2]` | `uint8` | 真实物理左手、右手与箱子的二值接触；不是接触力 |
| `policy_privileged_context` | `[T, 34]` | `float32` | 实际 policy privileged_state 末尾34维 |
| `policy_state_context` | `[T, 34]` | `float32` | 实际 policy state 末尾34维 |
| `privileged_self` | `[T, 463]` | `float32` | 原始 privileged_state 前463维机器人全身特征 |
| `robot/position` | `[T, 3]` | `float64` | 机器人 pelvis/root 派生缓存中的世界位置，m |
| `robot/quaternion` | `[T, 4]` | `float64` | 机器人 pelvis/root 派生缓存中的世界姿态，WXYZ |
| `state` | `[T, 64]` | `float32` | 64维原始本体观测；未经过 Teacher 的观测归一化器 |
| `terminated` | `[T]` | `uint8` | 正常任务完成终止标记；收尾时写入最后一行 |
| `timestamp` | `[T]` | `float64` | 采样时的 MuJoCo data.time，s |
| `truncated` | `[T]` | `uint8` | 达到最大步数等截断标记；收尾时写入最后一行 |
| `visible` | `[T]` | `bool` | 箱子至少有1个可见像素 |
| `visible_pixels` | `[T]` | `int64` | 箱子可见像素总数 |

没有保存 RGB、原始 segmentation、完整 qpos、每子步实际 torque 或独立 command dataset。三视图中的 RGB／第三人称是补渲染；Depth 来自原始 HDF5。

### 3.1 深度语义

共享配置：humanoidverse/config/sensors/d435i.yaml。

~~~yaml
name: d435i
parent_body: robot/torso_link
pos: [0.15, 0.0, 0.35]
quat: [0.579228, 0.405580, -0.405580, -0.579228]
quaternion_order: wxyz
fovy: 58.0
width: 128
height: 72
enabled_geom_groups: [0, 1, 2]
depth_clip_min_m: 0.0
depth_clip_max_m: 2.5
depth_normalization_max_m: 2.5
depth_output_size: [36, 64]
~~~

depth_mm 未执行模型使用的2.5 m裁剪／缩放。0表示原始非有限或非正值，65535表示 uint16 饱和，二者不同。恢复米制为 depth_mm.astype(float32)/1000。

现有 MJLab _get_depth_observation() 的处理顺序为：米制深度 → 无效／非正值置2.5 m → NCHW → bilinear 缩放36×64（align_corners=False）→ clip[0,2.5] → 除2.5。对应序列输入为 [B,T,1,36,64]。

producer 位置：humanoidverse/agents/envs/humanoidverse_mjlab.py:1927。Teacher 原动作推理不接收 depth；这项是现有相机预处理语义，供 Student 读取对齐。

### 3.2 state、last_action、history_actor

| state 切片 | 维数 | 内容／单位 |
|---|---:|---|
| [0:29] | 29 | 实际关节角减默认关节角，rad |
| [29:58] | 29 | 关节速度，rad/s |
| [58:61] | 3 | 机器人局部坐标中的重力方向 |
| [61:64] | 3 | 机器人局部角速度乘0.25 |

state 尚未经过 Teacher 观测归一化。与 last_action 合计93维；本报告不提前固定 Student 编码器。

对全部90条非首帧逐元素核对：last_action[t] == actions/current_action[t−1]，最大差0；Kick 对应 guard 混合后的最终动作。首帧来自初始化指令，不能假定全零，例如 Push episode000000 首帧 last_action L2范数约8.574。

官方 history_actor 长度4，按特征分块，块内最新历史在前：

| 切片 | 内容 |
|---|---|
| [0:116] | actions，4×29 |
| [116:128] | base_ang_vel，4×3 |
| [128:244] | dof_pos，4×29 |
| [244:360] | dof_vel，4×29 |
| [360:372] | projected_gravity，4×3 |

ActorObservation.build() 先返回旧 history，再写入本次本体量／传入的 previous current_action。因此最新 history action 比本行 last_action 还早一个控制周期；不能按“当前 state+last_action 简单堆4次”解释。history 不含物体 Context。

依据：producer humanoidverse/carry_goal_sim2sim.py:339–450。Student 闭环中的 previous action 必须来自自身实际执行历史。

### 3.3 Object Context 和实际 Teacher observation

| Context 切片 | 维数 | 内容 |
|---|---:|---|
| [0:3] | 3 | object − robot root，相对位置 |
| [3:9] | 6 | 相对旋转：旋转后的 +X tangent、+Z normal |
| [9:12] | 3 | 物体线速度 |
| [12:15] | 3 | 物体角速度 |
| [15:18] | 3 | goal − object |
| [18:20] | 2 | 左右手接触观测，可被控制器覆盖 |
| [20:26] | 6 | 左右手 contact point 的 root-local 位置 |
| [26:32] | 6 | 左右手 contact point − object |
| [32] | 1 | object_present |
| [33] | 1 | 缺省 task_id，复制 object_present |

上述向量在 root 局部坐标表达。三任务全部 raw object_context 的[32:34]均为1；实际 policy_state_context 中这两个位置还可能被mask成0，不能和raw字段混为一谈。

物体位置是 free-joint/body 原点。geom另有偏移和旋转，记录于 scene_parameters_json.box_config，不能直接把该位置视为几何中心。

实际 Teacher 输入可无损恢复为保存的 float32 observation：

其中 privileged_self 的463维依次为：root_height 1维、root-heading局部body位置90维、局部6D body旋转186维、局部body线速度93维、局部body角速度93维；包含30个机器人body及1个虚拟head。它是仿真全身观测，不等同于64维硬件本体量。

~~~python
teacher_observation = {
    "state": concatenate(state, policy_state_context),                 # [98]
    "privileged_state": concatenate(privileged_self, policy_privileged_context),  # [497]
    "last_action": last_action,                                       # [29]
    "history_actor": history_actor,                                   # [372]
}
teacher_z = actions_z                                                 # [256]
~~~

上面只是字段拼接示意，没有新建或运行 Teacher 包装。原始 observation 则在 state／privileged_state 尾部共同使用 object_context。

Push 强制 contact 可以只改 state，不改 privileged_state；两份实际 policy context 不能合并。raw_action 对应 controller 返回后的实际 policy observation，不保证对应原始 observation。HDF 根属性 observation_reconstruction 记录了这些拼接关系。

## 4. 时间同步与因果顺序

~~~text
20ms周期开始，timestamp=data.time
 → 读取当前 qpos/qvel 和 root/hand/contact 派生缓存
 → observation → controller.latent → 主 Actor 推理
 → 缩放裁剪／Kick可选混合 → q_target
 → Depth及所有观测／动作写入同一行
 → 4×5ms PD torque + mj_step
 → 更新成功窗口和终止状态
 → 下一控制周期
~~~

全部90条文件：control_dt=0.02s、physics_dt=0.005s；dataset长度一致。相邻 timestamp 最小0.01999999999999602s、最大0.020000000000010232s，与20ms的最大浮点差约1.03×10^-14s。

动作[t]在该行采样之后执行，作用于随后20ms区间。N个pre-control样本对应N×20ms动作区间；首尾timestamp差为(N−1)×20ms。三个实际采集循环没有额外 action-delay queue；checkpoint中的0–1步控制延迟是原训练DR，不能当作这些CPU采集循环已启用。

**现有数据内部有5ms偏差：** mj_step 在积分 qpos 前更新 xpos/xquat/geom/camera 等派生缓存。最后一个子步积分后没有再次 mj_forward，所以关节 qpos/qvel 和箱体 qpos 是当前边界值，root/hand/contact与相机派生缓存仍可早一个物理子步。state 自身也混合了关节量与缓存派生的重力／角速度。

此前回放核对中，保留记录root缓存位姿，并以 q−0.005*qdot 恢复非首帧渲染关节角后，Push代表帧重渲染Depth的p99差为0mm。箱体渲染缓存姿态没有单独保存，它的qpos与Depth仍可能相差5ms。

不改写、插值或整体平移原HDF5；BC应理解原控制行真正用到的输入和随后动作，不能把5ms偏差误当作完整20ms整帧偏移。

依据：producer carry_goal_sim2sim.py:48–50；Carry snapshot:2479–2587、Push:3244–3352、Kick:3325–3541。

## 5. 29维动作如何控制机器人

### 5.1 实际字段关系

~~~python
raw_action = policy.act(policy_observation, latent, mean=True)[0].detach().cpu().numpy()
current_action = np.clip(
    raw_action * float(robot_training.normalize_action_to),
    -args.action_clip, args.action_clip,
)
# Kick 在这里还可能混入 quiet policy 动作。
q_target = np.clip(
    defaults + current_action * target_scale,
    limits[:, 0], limits[:, 1],
)
~~~

raw_action 是网络 tanh 均值，29维无量纲；mean=True不加分布采样噪声。数据范围[-1,1]。current_action 是最终执行无量纲指令u，数据范围[-5,5]。q_target 是绝对关节位置目标（rad），不是关节观测、速度或torque。

主raw_action与prompt在额外quiet Actor调用之前就快照；后续调用不会替换主标签。原数据没有每物理子步实际torque标签。

### 5.2 尺度、关节顺序、PD参数及限位

正式producer代码：

~~~python
defaults = np.asarray([robot_training.default_joint_angles[name] for name in joint_names])
kp = np.asarray([_match_joint_parameter(name, robot_training.stiffness) for name in joint_names])
kd = np.asarray([_match_joint_parameter(name, robot_training.damping) for name in joint_names])
effort = np.asarray(robot_training.effort_limits)
limits = np.asarray([robot_training.robot.joint_ranges[name] for name in joint_names])
base_scale = np.asarray([
    float(robot_training.action_scale_overrides.get(name, robot_training.action_scale))
    for name in joint_names
])
target_scale = base_scale * effort / kp
~~~

normalize_action_to=5，实际CLI action_clip=5。基础action_scale=0.25，腰yaw/roll/pitch覆盖值为0.0334827/0.023751/0.08。有效位置尺度S还要乘effort/Kp，**不是统一0.25**。

配置存在effort_limit_scale=0.8，但这些正式CPU循环直接使用effort_limits，没有额外乘0.8。下表记录实际采集接口，不把训练配置意图代入。位置限位来自XML joint_ranges。

动作顺序是官方robot spec的actuated joint顺序。30份Carry生成config除XML路径外与官方训练profile完全相同，已逐份比对。

| 索引（从0开始） | 关节名 | 默认角 rad | Kp | Kd | 力矩限幅 Nm | S（rad / u） | q_target 限位 rad |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | `left_hip_pitch_joint` | -0.1 | 99.09843 | 6.3088 | 139 | 0.350661459 | [-2.5307, 2.8798] |
| 1 | `left_hip_roll_joint` | 0 | 99.09843 | 6.3088 | 139 | 0.350661459 | [-0.5236, 2.9671] |
| 2 | `left_hip_yaw_joint` | 0 | 40.17924 | 2.55789 | 88 | 0.547546444 | [-2.7576, 2.7576] |
| 3 | `left_knee_joint` | 0.3 | 99.09843 | 6.3088 | 139 | 0.350661459 | [-0.087267, 2.8798] |
| 4 | `left_ankle_pitch_joint` | -0.2 | 28.50125 | 1.81445 | 50 | 0.438577255 | [-0.87267, 0.5236] |
| 5 | `left_ankle_roll_joint` | 0 | 28.50125 | 1.81445 | 50 | 0.438577255 | [-0.2618, 0.2618] |
| 6 | `right_hip_pitch_joint` | -0.1 | 99.09843 | 6.3088 | 139 | 0.350661459 | [-2.5307, 2.8798] |
| 7 | `right_hip_roll_joint` | 0 | 99.09843 | 6.3088 | 139 | 0.350661459 | [-2.9671, 0.5236] |
| 8 | `right_hip_yaw_joint` | 0 | 40.17924 | 2.55789 | 88 | 0.547546444 | [-2.7576, 2.7576] |
| 9 | `right_knee_joint` | 0.3 | 99.09843 | 6.3088 | 139 | 0.350661459 | [-0.087267, 2.8798] |
| 10 | `right_ankle_pitch_joint` | -0.2 | 28.50125 | 1.81445 | 50 | 0.438577255 | [-0.87267, 0.5236] |
| 11 | `right_ankle_roll_joint` | 0 | 28.50125 | 1.81445 | 50 | 0.438577255 | [-0.2618, 0.2618] |
| 12 | `waist_yaw_joint` | 0 | 40.17924 | 5 | 88 | 0.073333333 | [-2.618, 2.618] |
| 13 | `waist_roll_joint` | 0 | 28.50125 | 5 | 50 | 0.041666594 | [-0.52, 0.52] |
| 14 | `waist_pitch_joint` | 0 | 40 | 5 | 50 | 0.100000000 | [-0.52, 0.52] |
| 15 | `left_shoulder_pitch_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-3.0892, 2.6704] |
| 16 | `left_shoulder_roll_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-1.5882, 2.2515] |
| 17 | `left_shoulder_yaw_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-2.618, 2.618] |
| 18 | `left_elbow_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-1.0472, 2.0944] |
| 19 | `left_wrist_roll_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-1.97222, 1.97222] |
| 20 | `left_wrist_pitch_joint` | 0 | 8.61103 | 0.5482 | 13.4 | 0.389035923 | [-1.61443, 1.61443] |
| 21 | `left_wrist_yaw_joint` | 0 | 8.61103 | 0.5482 | 13.4 | 0.389035923 | [-1.61443, 1.61443] |
| 22 | `right_shoulder_pitch_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-3.0892, 2.6704] |
| 23 | `right_shoulder_roll_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-2.2515, 1.5882] |
| 24 | `right_shoulder_yaw_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-2.618, 2.618] |
| 25 | `right_elbow_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-1.0472, 2.0944] |
| 26 | `right_wrist_roll_joint` | 0 | 14.25062 | 0.90722 | 25 | 0.438577409 | [-1.97222, 1.97222] |
| 27 | `right_wrist_pitch_joint` | 0 | 8.61103 | 0.5482 | 13.4 | 0.389035923 | [-1.61443, 1.61443] |
| 28 | `right_wrist_yaw_joint` | 0 | 8.61103 | 0.5482 | 13.4 | 0.389035923 | [-1.61443, 1.61443] |

依据：producer Push snapshot:2723–2731、Carry:1954–1962、Kick:2791–2799；configs/robots/g1_29dof.yaml。

### 5.3 每个物理子步

~~~python
torque = np.clip(
    kp * (q_target - data.qpos[qpos_addresses])
    - kd * data.qvel[qvel_addresses],
    -effort, effort,
)
data.ctrl[actuator_indices] = torque
mujoco.mj_step(model, data)
~~~

每20ms固定一次位置目标，4个5ms子步重新计算限幅PD力矩。目标速度为0。上层不是直接速度控制或Actor直接输出torque。

全部129,502帧都核对了：
clip(defaults+current_action*S, joint_ranges).astype(float32) 与 actions/q_target 逐元素最大差0。

### 5.4 Kick动作混合不能忽略

| 任务 | 帧数 | current_action与clip(5×raw_action)不同帧数，阈值1e-5 | 最大逐维差 |
|---|---:|---:|---:|
| Push | 36,223 | 0 | 0 |
| Carry | 33,942 | 0 | 0 |
| Kick | 59,337 | 11,610 | 3.2452898 |

Kick正式launcher开启height guard，手臂/腰/腿最大混合权重为1.00/0.65/0.35。guard及其他启用的stand分支可能用同一冻结Actor、get_up_stand latent和masked observation生成quiet_action，再混入主动作：

~~~python
current_action[indices] = (
    (1.0 - weight) * current_action[indices]
    + weight * quiet_action[indices]
)
~~~

producer位置：Kick snapshot:3325–3439；tasks/kick_box/run_interactive_height_guard_e.sh:27–35。

**待人工确认的动作契约：** 主I-BFM Actor蒸馏对应raw_action；替代完整Teacher执行策略时，需要明确guard后的current_action／q_target对应方式。三者不能笼统等同为“29维关节动作”。本报告不擅自选择Student输出域。

## 6. Teacher实际执行接口

### 6.1 checkpoint身份及shape

三个任务使用同一common checkpoint。原model_folder为原项目tasks/common/checkpoint_ref，checkpoint链接真实指向原仓库checkpoints/ibfm-166m。

Teacher权重位置：

~~~text
/home/nuaa/zbz/I-BFM-Code/checkpoints/ibfm-166m/
  config.json
  init_kwargs.json
  train_status.json
  model/config.json
  model/init_kwargs.json
  model/model.safetensors

model.safetensors: 3,399,326,624 bytes
SHA256:
25b0d98c83f059289e97a3634cd04dd211dafb674c341e783fd86cb1ffd41cd9
~~~

读取init_kwargs.json确认action_dim=29：

| public policy.act输入 | 单步batch shape |
|---|---|
| state | [B,98] |
| privileged_state | [B,497] |
| last_action | [B,29] |
| history_actor | [B,372] |
| z，独立参数 | [B,256] |
| mean action输出 | [B,29] |

模型为FBcprAuxModel，sphere_log_mode=actor。Actor filter选state/last_action/history_actor，合计499维观测；Backward filter选state/privileged_state，合计595维，输出256维。Actor的state已含34维物体真值，且prompt通过Backward间接依赖privileged_state。

本轮只读取配置、清单和校验字节，没有加载权重为Teacher网络做forward。

### 6.2 三个正式任务调用链

~~~text
Push:
run_interactive.sh
 → two_stage_timed_acquire_sim2sim.py
 → reacquire_sim2sim.py
 → push_box_sim2sim.py
 → tasks/push_box/controller_snapshot/carry_phased_sim2sim.py::run()

Carry:
tasks/carry_box/run_interactive.sh
 → z_aware_height_banded_sim2sim.py
 → rolling/near-align/closed-loop wrappers
 → tasks/common/controller_snapshot/carry_base/controller_snapshot/
     carry_phased_sim2sim.py::run()

Kick:
tasks/kick_box/run_interactive.sh
 → run_interactive_height_guard_e.sh
 → run_record_cpu_compatible.sh
 → kick_box_sim2sim.py
 → tasks/kick_box/controller_snapshot/carry_phased_sim2sim.py::run()
~~~

三个run复用carry_goal_sim2sim.py的场景／观测辅助函数，但各自保留正式控制循环。实际为原生CPU MuJoCo完整场景，不是MJLab rollout。

实际关键调用：

~~~python
policy = load_model_from_checkpoint_dir(
    args.model_folder / "checkpoint", device=device.type, strict=False
).to(device).eval()

observation = observer.build(...)
observation["privileged_state"] = _build_privileged_state(...)

# raw observation在controller修改之前快照
policy_observation, latent, mode = controller.latent(
    policy, observation, metrics, ...
)
# actual policy observation再次快照
raw_action = policy.act(policy_observation, latent, mean=True)[0].detach().cpu().numpy()
~~~

这是既有调用节选，不是新兼容层。采集路径no-grad/eval，Teacher权重不更新。批量入口是scripts/collect_object_state.py::_environment/collect_task，使用原launcher。

| 操作 | producer文件／位置 |
|---|---|
| state/history构造 | humanoidverse/carry_goal_sim2sim.py::ActorObservation.build:375–450 |
| Carry快照及主标签 | common base snapshot::run:2460–2530 |
| Push快照及主标签 | Push snapshot::run:3225–3295 |
| Kick快照及主标签 | Kick snapshot::run:3306–3485 |
| Depth读取 | carry_goal_sim2sim.py::_render_d435i:183–229 |
| schema3分拆保存 | agents/buffers/object_state.py::append:356–429 |
| 主prompt hook | object_state.py::_capture_actor_prompt:295–300 |

### 6.3 真正导入的Actor与物体特权来源

Carry的PYTHONPATH优先common overlay；Push/Kick优先task-local overlay，再common overlay和仓库根。包使用pkgutil.extend_path。

~~~text
Carry: tasks/common/code_overlay/humanoidverse/agents/fb/model.py
Push: tasks/push_box/runtime_dependencies/code_overlay/humanoidverse/agents/fb/model.py
Kick: tasks/kick_box/runtime_dependencies/code_overlay/humanoidverse/agents/fb/model.py
~~~

三份overlay内容相同；继承链FBcprAuxModel→FBcprModel→FBModel，ResidualActor来自agents/nn_models.py。不能只看仓库根fb/model.py推断正式路径。

实际overlay：

~~~python
normalized_obs = self._normalize(obs)
prompt = self.actor_prompt(normalized_obs, z)
return self._actor(normalized_obs, prompt, std)
~~~

sphere_log_mode=actor时：
p = sphere_log_map(B(normalized_obs), project_z(z))。

B读取state与privileged_state，所以p明确受当前箱体真值影响。z来自任务latent文件，并按含真值metrics的控制器选择／混合；都不能作为本轮感知Student输入。

Push强制contact和Push/Kick部分阶段mask发生在Teacher输入侧。Push drive强制contact可只改state、不改privileged_state；某些policy输入被mask也不意味着阶段判断、latent选择停止看真值。Kick还有主Actor之后的动作混合。

Teacher标签重放应以policy_state_context和policy_privileged_context恢复实际输入，不能用raw object_context代替。

## 7. Student输入及合法命令边界

| 信息 | 本轮是否可作Student输入 | 原因 |
|---|---|---|
| 处理后的depth_mm | 可以 | 深度传感器输入 |
| 64维state | 可以 | 关节编码器、IMU及既有本体观测 |
| last_action | 可以 | 过去实际指令；闭环来自Student自身 |
| history_actor | 可作已有本体历史 | 不含物体Context，时序见3.2 |
| attrs.task／任务路径 | 可以提供任务身份 | 外部任务选择，区分三个任务 |
| goal_position | 可作外部目标命令来源 | 部署中需由上游实际提供 |
| 合法robot pose estimate变换目标 | 有条件 | 需部署可用定位，不能偷用仿真root真值 |
| robot/position、robot/quaternion | 不能默认合法 | 文件里是仿真世界坐标真值 |
| object_context、policy_*_context | 不可以 | 物体真值、目标−物体差等 |
| privileged_self | 不作本轮输入 | 仿真全身特权量 |
| object/* | 不可以 | 物体真值 |
| actions/z、actions/actor_prompt | 不可以 | Teacher latent／特权prompt |
| 当前raw/current/q_target | 不可以 | 当前监督标签／执行结果 |
| physical_contact及visibility统计 | 不作本轮输入 | 仿真接触／segmentation派生，可离线分组 |
| phase、mode | 不可以 | 含真值metrics的状态机结果 |

goal_position在本批所有90条episode内均恒定，与根属性目标一致。目标可能由初始箱位加CLI offset下达；它一旦作为命令提供，和每步依赖箱体真值的goal−object不同。

当前没有独立command向量dataset。本报告只确认task与目标来源，不固定C维数、编码方式或CNN／GRU结构。

## 8. 质量、边界及已有split

| 任务 | 成功／失败attrs.success | task_complete／max_steps | train／val／test |
|---|---:|---:|---:|
| Push | 29／1 | 29／1 | 24／3／3 |
| Carry | 24／6 | 24／6 | 24／3／3 |
| Kick | 23／7 | 22／8 | 24／3／3 |
| 合计 | 76／14 | 75／15 | 72／9／9 |

全部schema_version=3、finalized=1。G1.4已有统计valid=90、incomplete=0、corrupt=0、quality_ok=90。失败轨迹没有删除。

success_definition=final_physical_window_v1，与ever_completed分开。Push/Kick看目标距离、箱速、抬升、upright及机器人未跌倒；height-banded Carry看3D终点距离、箱速、upright等。不能仅按complete/stop阶段认定成功。

Push/Kick物理窗口25步，代表Carry为10步；满足后再连续采集100步才提前结束，条件丢失则重置。Kick有1条max_steps结束时满足最终物理窗口，但没有以task_complete提前结束，所以两种统计不同。

terminated=1共75行、truncated=1共15行，均为文件收尾标记。非连续事件共90行，均为各episode初始目标改变bit1；本批没有bit2箱子重定位或bit4强制跌倒。物理reset必须按独立episode切历史。

现有split seed=4728，按各任务episode做80/10/10；每任务24/3/3。三个集合无重复、覆盖全部90条，不重新随机按frame划分。使用data/object_state_g14中的train.txt/val.txt/test.txt及split.json。

实际初始条件读取initial_conditions_json，采样请求读取scene_parameters_json.sampling_environment：

| 项目 | 配置范围 | 实际观察范围 |
|---|---|---|
| Push/Kick初始距离 | 0.8–1.2m | 0.807403–1.190658m |
| 目标offset X | 1.8–2.2m | 1.810795–2.157286m |
| 目标offset Y | −0.3–0.3m | −0.297242–0.293104m |
| Carry初始距离 | 分层1.3–1.7、1.7–2.1、2.1–2.5m | 1.337774–2.490658m |
| Carry目标高度 | 0.55／0.65／0.75m | 同左 |
| episode seed | 166559744＋任务内编号 | 166559744–166559773 |

configured_initial_distance是配置值，initial_distance为首帧实际XY距离，不能混用。上述成功数量是已有采集样本标签，不是本轮新跑的Teacher／Student闭环结果。

## 9. 已查询运行环境

| 项目 | 值 |
|---|---|
| Python | 3.10.12 |
| 解释器 | /home/nuaa/zbz/I-BFM-Code/ibfm/.venv/bin/python |
| PyTorch | 2.7.1+cu126 |
| PyTorch CUDA runtime | 12.6 |
| GPU | NVIDIA RTX A5000，compute capability 8.6 |
| 可查询总显存 | 25,274,089,472 bytes，约23.54GiB |
| h5py | 3.16.0 |
| MuJoCo | 3.8.1 |

CUDA设备属性为只读查询，没有运行模型forward。系统NVML／图形库与内核版本不匹配，CUDA可用不代表GPU EGL可用；已授权的视频回放使用软件EGL，不将它当训练吞吐量。

本机conda activate bs无可用conda命令；实际使用以上.venv，未改系统驱动或main环境。

## 10. 下一阶段需要确认的动作契约

数据已经区分主Actor输出与完整执行指令，但二者在Kick中不同。首版Student设计前需明确a_T选哪一个域及对应执行映射，不能仅按29维shape推断绝对关节角。本报告不擅自选择输出域。

本轮没有新实现或启动Student网络、BC训练、DAgger或闭环评测。

## 附录 A：每个文件的实际 T

文件名是episode_<后缀>.h5；下表T结合第3节给出任意dataset的完整shape。

| episode 后缀 | Push T | Carry T | Kick T |
|---|---:|---:|---:|
| `000000` | 2421 | 580 | 1167 |
| `000001` | 699 | 514 | 821 |
| `000002` | 967 | 671 | 2386 |
| `000003` | 1440 | 3000 | 1872 |
| `000004` | 925 | 547 | 3000 |
| `000005` | 1606 | 576 | 1307 |
| `000006` | 1576 | 3000 | 1719 |
| `000007` | 725 | 3000 | 866 |
| `000008` | 1254 | 3000 | 3000 |
| `000009` | 1211 | 606 | 2348 |
| `000010` | 1231 | 586 | 1948 |
| `000011` | 778 | 640 | 2470 |
| `000012` | 957 | 594 | 2741 |
| `000013` | 797 | 573 | 879 |
| `000014` | 3000 | 648 | 2434 |
| `000015` | 2423 | 488 | 3000 |
| `000016` | 869 | 545 | 2989 |
| `000017` | 893 | 563 | 3000 |
| `000018` | 1025 | 3000 | 3000 |
| `000019` | 868 | 572 | 2151 |
| `000020` | 668 | 552 | 895 |
| `000021` | 845 | 560 | 1048 |
| `000022` | 1514 | 643 | 866 |
| `000023` | 854 | 3000 | 982 |
| `000024` | 1038 | 533 | 1079 |
| `000025` | 983 | 534 | 3000 |
| `000026` | 1053 | 622 | 3000 |
| `000027` | 1054 | 861 | 1028 |
| `000028` | 1010 | 602 | 1341 |
| `000029` | 1539 | 2332 | 3000 |

## 附录 B：全部70个根属性

属性集合相同；值按各episode单独读取。phase_mapping/mode_mapping是JSON，ID按该条轨迹首次出现顺序分配，不能跨文件直接聚合数字ID。

~~~text
actor_prompt_source
angular_velocity_unit
box_mass
box_size
camera_color_flags_scope
camera_data_types
camera_enabled_geom_groups
camera_fovy
camera_height
camera_name
camera_parent_body
camera_position
camera_quaternion
camera_quaternion_order
camera_render_shadow_flag
camera_render_texture_flag
camera_width
checkpoint_path
configured_initial_distance
control_dt
depth_invalid_encoding
depth_processing
depth_unit
discontinuity_definition
discontinuity_kind_mapping
episode_id
ever_completed
finalized
goal_position
goal_position_coordinate_frame
initial_box_position
initial_box_rotation
initial_conditions_json
initial_distance
initial_robot_position
initial_robot_rotation
joint_target_unit
linear_velocity_unit
mode_mapping
model_depth_clip_max_m
model_depth_clip_min_m
model_depth_normalization_max_m
model_depth_processed_output_size
num_steps
object_position_reference
observation_reconstruction
observation_schema
phase_mapping
physical_contact_order
physical_contact_source
physics_dt
position_coordinate_frame
position_unit
post_success_definition
post_success_steps
post_success_steps_collected
quaternion_order
sample_timing
scene_parameters_json
schema_version
seed
seed_known
success
success_definition
success_hold_steps
success_unknown_value
success_window_steps
task
termination_reason
velocity_coordinate_frame
~~~

## 附录 C：producer源码溯源及隔离检查

以下是实际producer工作树的读取哈希，不表示这些main文件已合入蒸馏分支：

~~~text
humanoidverse/agents/buffers/object_state.py
cb4d9df4b6d4cafa688727e3329201c5802a2972a50f359877960a0294580db4

humanoidverse/carry_goal_sim2sim.py
9faab73fc18323ebba7a684990f49dfe60afdc82481c77ee2c1ea87e9a18e210

humanoidverse/config/sensors/d435i.yaml
0c7a983da043a436f72853b3bb59bc55defd3f8f47fa7e224fb956ff5753683a

tasks/push_box/controller_snapshot/carry_phased_sim2sim.py
9edf8ba3185f6ead1c6d14162b6ab5cedaa2ad0f7996bf3820fc8ac40439a942

tasks/common/controller_snapshot/carry_base/controller_snapshot/carry_phased_sim2sim.py
108e2a926e1a155cedf5783e4fd73e1aaeb3531a42831905a1360e882456a747

tasks/kick_box/controller_snapshot/carry_phased_sim2sim.py
199a458d3e9ef43c56d262e29a76b602d566ce6e795043bc0e71c207034232b8
~~~

审计完成后，按用户要求完成了普通分支整理、额外 worktree 移除、G1.4 脚本归档及三个分支的远程同步；文件安置完成后删除了临时 stash。回放脚本直接读取schema3并复用基点已有场景／相机函数，不依赖状态重建实验源码。

原始90条数据、Teacher权重及原有源码没有改写。本报告单独提交到 teacher-student-distillation；replay_object_state.py 和 test.py 不包含在本次报告提交中。
