# I BFM 动态 z Student 七组蒸馏实验归档报告

归档日期：2026年12月11日，北京时间。正式实验交付于2026年12月10日22时52分完成；本报告记录实际训练、独立闭环评价、条件动作诊断及后续清理。

## 1 结论

七组Student均训练到360轮并通过预定训练Loss平台标准，但每方法在validation、独立干净test、传感噪声test的Push、Carry、Kick均为最终成功0/10、曾经成功0/10、跌倒10/10。Teacher干净test分别为8/10、10/10、6/10，场景与成功判据具有可达性。

多行为评价完成30个条件、240条轨迹；所有Student末1秒直立率均为0。低训练误差与低训练集拟合误差没有在本设定下转化为有效闭环行为。根因尚未定位，不能将失败写成已证实的分布偏移，也不能据此认定这些方法在其他数据、架构或训练设置下普遍无效。

本轮没有执行DAgger、PPO、完整FB重训练或新状态估计训练。Student接收原始动态canonical z，Actor无在线Backward/LOGO；上层技能控制器和Kick guard仍为特权Oracle，因此并非完整非特权Agent验证。

按用户后续授权，学生权重、实验视频、原始运行日志，以及评估HDF5和评估逐帧CSV/NPZ已删除。原始Teacher训练HDF5、CF派生标签、Goal参考、采集侧旁路CSV、场景、指标、summary和源码证据保留。旧Student现不能直接加载推理或续训；恢复模型需要重新训练，本次没有重建评估轨迹。

## 2 代码与计算版本

| 项目 | 实际记录 |
| --- | --- |
| 实验执行临时仓库（历史，已删除） | /data/zhuobuzhen/I-BFM-Code-student-ablation |
| 当前归档主仓库 | /data/zhuobuzhen/I-BFM-Code |
| 工作目录 | ibfm |
| 执行分支 | experiment/student-s4-ablation |
| 当前归档分支 | archive/student-s4-ablation-20261211 |
| 基线commit | 3f9a0470969f9480db1dd23daecbd7970c0bfe29 |
| 代码归档commit | b0d6ae457fc220f7da6fa157819602d5cb4470aa |
| 代码提交范围 | 24个源码和已有运行脚本文件 |
| 实际硬件 | 4090服务器，NVIDIA GeForce RTX 4090 D |
| 软件元数据 | Python 3.10.12，PyTorch 2.7.1，MuJoCo 3.8.1，h5py 3.16.0 |
| Git操作 | 本地归档提交，没有push |
| 保护范围 | 主项目活跃分支、HEAD、暂存区保留；旧实验单独归档 |

原protocol中git_commit_or_push=false描述执行阶段；归档提交发生在实验结束后。报告和证据由后续Docs提交保存，以本分支git log为准。隔离clone当前origin指向官方I-BFM-Code，本轮没有修改remote或推送。A5000未用于本轮计算。

| 源码阶段 | 实际变化 |
| --- | --- |
| v1/v2 | 初始数据准备、七组训练、Teacher和正式闭环接口，保留源码快照/哈希 |
| v3 | 显式续训学习率覆盖，保留AdamW矩、轮数和历史 |
| v4 | 有序CPU预取、固定Teacher Q缓存、原z与K个CF z合并查询，GRU只编码一次 |
| v5 | 整批episode放入GPU，chunk在GPU取片；架构、损失、FP32与样本契约不变 |
| 交付修复 | B candidate结构读取及源视频额外首帧对齐，不改变实验指标 |
| 事后代码归档 | b0d6ae4，保存实际源码和11个运行脚本 |
| 事后报告归档 | 保存本报告、原指标、配置、清理记录与复现证据 |

source_version_v1…v5.json及tar.gz快照保留历史源码。不同GEMM batch shape可能产生FP32舍入差异，不宣称逐比特等价。GPU共享争用、迁移和阶段来源见resource_events.jsonl与continuation计划。

## 3 数据来源及标签角色

以下旧目录名描述执行时来源，当前规范目录见第16节。未在4090取回原A5000旧90条。本轮重新采集下面的数据，不能称为找回旧90条或原270条历史数据。全部有效失败轨迹参与训练，没有按成功过滤。

| 新Teacher任务数据 | episode | 控制帧 | 物理成功episode |
| --- | --- | --- | --- |
| push_box | 90 | 96679 | 89 |
| carry_box | 90 | 86413 | 80 |
| kick_box | 90 | 201167 | 54 |
| 合计 | 270 | 384259 | 223 |

- `data/ibfm_teacher_tasks_270_v1`：每任务90条，共270条、384259帧。
- `data/ibfm_teacher_behavior_90_v1`：locomotion/recovery/switching各30条，每条1500帧，共135000帧。使用正式原生MuJoCo世界，箱子置远处；不是新建独立机器人环境。
- 两个360数据方法共519259帧。270方法全量使用270条，360方法全量使用360条，训练episode没有重新划分train/val/test。
- `data/ibfm_goal_reference_3_v1`：3条独立参考，只供评价，不加入训练或CF bank。
- 独立验证/测试使用新的场景条件，与训练集内拟合分开。

behavior90清单中的箱子physical_successes=0不表示运动轨迹无效；箱子任务完成不是这些运动/恢复/切换数据的目标。

| 数据 | 语义及边界 |
| --- | --- |
| Teacher训练HDF5 | depth_mm、state、last_action、官方history_actor、逐帧canonical z、Teacher raw_action等 |
| CF sidecar | 在同一保存状态/真实历史上，查询K个z的Teacher动作；不构造虚假连续轨迹 |
| Student B评价HDF5（现已清理） | raw_action是实际Student主Actor输出，actor_prompt是同状态Teacher比较参考；不能直接当DAgger教师标签 |
| 任务评价trace（已清理）/summary（保留） | Student实际访问状态、执行动作、动态z和事件；本轮没有回流训练 |
| Goal参考与latent | 独立reference的frame500 GoalInference，只用于评价 |

原始schema、history_actor内部布局和逐帧z保持原值。深度uint16毫米恢复为米；0替换为2.5m；65535为65.535m，保留到bilinear resize之后再clip。resize至36×64，align_corners=False，clip[0,2.5]后除以2.5。Student不读取Object Context、privileged_self、物体真值、prompt、phase/mode或visibility作为输入。

CF360 main与shards共有361个共享inode对应722个HDF5路径，包含bank/sidecar。它们不是独立的两套训练样本，du统计必须去重。本轮全部保留，未按缓存删除。

### 3.1 相机和渲染条件

D435i复用humanoidverse/config/sensors/d435i.yaml；这是本虚拟安装的配置，不代表实体D435i的唯一安装位置。相机与机器人、箱子、地面、目标处于同一正式MjModel/MjData，没有独立机器人渲染世界。本轮不随机化相机安装参数。

| 参数 | 实际值 |
| --- | --- |
| name / parent_body | d435i / robot/torso_link |
| pos | [0.15, 0.0, 0.35] |
| quat / 顺序 | [0.579228, 0.405580, -0.405580, -0.579228]，wxyz |
| fovy | 58.0度 |
| 原始width × height | 128 × 72 |
| 处理后H × W | 36 × 64 |
| geom groups | [0, 1, 2] |
| 深度clip / 归一化上限 | [0.0, 2.5] m / 2.5 m |
| textures / shadows | true / true，沿用配置 |

_render_d435i在正式scene中隐藏指定goal marker的geom，避免目标标记作为视觉捷径；第三人称仍可显示目标。采集和Student推理使用米制depth，存储转换uint16毫米；SAVE_MP4=0时不渲染RGB。segmentation只产生可见性诊断标签，不作为Student输入。

## 4 模型与控制接口

Teacher使用原I-BFM normalizer、Backward/LOGO及Actor，冻结后mean=True查询。Student继承ResidualActor，复用官方input_filter、embedding、policy和动作分布；完全删除34维Object Context，没有零占位或状态预测填充。

~~~text
robot_state[B,T,64] + last_action[B,T,29] + history_actor[B,T,372]
 -> 固定官方normalizer/input_filter -> obs[B,T,465]
obs -> embed_s -> [B,T,1024]
concat(obs,z[256]) -> [B,T,721] -> embed_z -> [B,T,1024]

depth[B,T,1,36,64] -> CNN16/32/64 -> [B*T,64,5,8]
 -> Flatten2560 -> Linear128
raw robot_state+last_action[B,T,93] -> Linear+ELU -> [B,T,128]
concat(visual,proprio)[B,T,256] -> 单层GRU256 -> memory[B,T,256]
concat(s_embedding,z_embedding,memory)[B,T,2304]
 -> fusion Linear -> [B,T,2048] -> 原policy/distribution -> raw_action[B,T,29]
hidden/next_hidden[1,B,256]
~~~

Teacher观测499维、embed_z输入755维；Student为465与721维。变化的首个输入Block含LayerNorm/Linear/bias重新初始化，后续兼容embedding及policy继承Teacher；感知、GRU、fusion正常初始化。Student网络联合训练，normalizer统计固定。Actor分支用官方归一化，Proprio MLP用原始state+last_action；Depth在模型外预处理。

单步/序列共用参数。hidden由外部按episode管理，不因z或目标切换重置。没有Student Backward、在线LOGO、prompt预测、z-to-p、task one-hot、残差Adapter或cross-attention。

raw_action是29维主Actor动作，不是绝对关节目标。执行沿原任务乘5、clip[-5,5]、映射q_target/PD。Kick另有原guard和quiet/stand混合；本轮BC始终监督主Teacher raw_action，不把guard后动作混作同一标签。

## 5 方法和实际损失

| 方法 | 训练episode | 损失/增强 |
| --- | --- | --- |
| baseline270 | 270 | BC |
| depth_aug270 | 270 | BC，深度延迟+噪声+dropout+遮挡 |
| counterfactual270 | 270 | BC + 1.0 CF_MSE，K=4 |
| feature270 | 270 | BC + 0.1 pre-policy feature MSE |
| fb_value270 | 270 | BC + 0.01 FB_hinge |
| counterfactual360 | 360 | BC + 1.0 CF_MSE，增加90条多行为 |
| counterfactual_fb360 | 360 | BC + 1.0 CF_MSE + 0.01 FB_hinge |

~~~text
L_BC = mean_valid_frames,29 (a_student - a_teacher_raw)^2
L_CF = mean_valid_frames,K,29 (a_student(obs,memory,z_k) - a_teacher(s_priv,z_k))^2
L_feature = mean_valid_frames,2048 (f_student - f_teacher_pre_policy)^2
L_FB = mean_valid_frames ReLU(Q_teacher(s,z,a_teacher_raw) - Q_teacher(s,z,a_student))
~~~

CF从明确列出的训练episode canonical z去重bank采样，每状态K=4不同z且排除原z近重复条件。不是任意球面采样、完整官方技能bank或所有reward家族。真实感知记忆编码一次，原z与CF查询共享memory，不为反事实条件推进GRU或物理仿真。

feature target是Teacher原Actor进入policy MLP前2048维特征，含Student未必可观测的信息，特征对齐本身不证明部署可观测性。

FB实际用官方value_prompt，不能直接套canonical z点积：
~~~text
p_V = Teacher.value_prompt(N(s), z)
q_i = <F_i(N(s), p_V, a), p_V>
Q = mean_i(q_i) - beta * sum_{i != j}|q_i-q_j| / (n*(n-1))
~~~

beta来自checkpoint actor_pessimism_penalty，本次实际为0.5。惩罚是head间两两绝对差，不是标准差。Teacher参数冻结，但Q对Student action保留梯度。原标签动作的Teacher Q按帧缓存FP32，Student Q实时计算；辅助项是单边hinge，不是无BC约束最大化Q。训练侧的CF/feature/FB监督可读取特权标签，Student部署forward输入保持不变。冻结critic上Q增大不能直接证明物理改进；分布外价值误差未被排除，也未证明它是本轮失败原因。

深度增强在每episode随机因果延迟0–2帧；归一化深度加std=.01高斯噪声后clamp；3%像素置远平面1；25%概率加高宽各约1/4的远平面块。noise test采用同一扰动器，以episode seed固定随机生成器。

## 6 训练配置与平台标准

AdamW、batch8、chunk64、weight_decay=1e-4、clip=1、seed4728、FP32。1–200轮LR=1e-4，201–360轮3e-5。保留episode内顺序，跨chunk传hidden后detach；新episode重置。padding不计loss，已结束slot不会将padding回流给有效hidden。

预算从100延至200、300、350、360，依据训练Loss平台标准，不用test调整结构/损失或搜索epoch。350轮深度增强均值变化约5.009997%，没有放宽5%阈值，所有方法再训练10轮。每方法只接受一个共同预算的完整epoch0360 final，不用BC100/300替代。

平台判据为total_loss最近20轮与此前20轮均值的绝对相对变化≤5%，最近20轮CV≤10%。它只描述数值平台，不代表最优策略或闭环稳定。共同360轮也不等compute：270组AdamW实际step544463，360组692221。

| 方法 | 均值变化% | CV% | 末轮BC train RMSE | optimizer step | 平台通过 |
| --- | --- | --- | --- | --- | --- |
| baseline270 | 4.2967 | 3.1801 | 0.002816 | 544463 | True |
| depth_aug270 | 4.6451 | 3.1558 | 0.002846 | 544463 | True |
| counterfactual270 | 4.9697 | 1.8759 | 0.003475 | 544463 | True |
| feature270 | 2.6082 | 2.0287 | 0.003953 | 544463 | True |
| fb_value270 | 0.0458 | 8.8526 | 0.010452 | 544463 | True |
| counterfactual360 | 4.3250 | 2.1449 | 0.003247 | 692221 | True |
| counterfactual_fb360 | 1.7376 | 6.3779 | 0.008429 | 692221 | True |

![训练曲线](../../runs/student_ablation_v1/delivery_v1/training_loss_curves.png)

各方法total_loss含不同辅助项，不应按其绝对大小排序方法。末轮BC train RMSE是训练过程记录，不是validation。

## 7 共同270条训练集因果拟合

所有最终模型在共同270条384259帧上完整episode因果推理，训练重叠270/270，scope=training-set fitting，不是hold-out。

| 方法 | Push RMSE | Carry RMSE | Kick RMSE | 总体RMSE | 总体MAE |
| --- | --- | --- | --- | --- | --- |
| baseline270 | 0.004798 | 0.003713 | 0.003791 | 0.004052 | 0.002616 |
| depth_aug270 | 0.003837 | 0.003580 | 0.003486 | 0.003599 | 0.002397 |
| counterfactual270 | 0.004454 | 0.005079 | 0.004237 | 0.004493 | 0.002961 |
| feature270 | 0.006426 | 0.006996 | 0.005488 | 0.006096 | 0.003863 |
| fb_value270 | 0.009758 | 0.015201 | 0.009458 | 0.011079 | 0.007596 |
| counterfactual360 | 0.003493 | 0.004389 | 0.003702 | 0.003818 | 0.002512 |
| counterfactual_fb360 | 0.006271 | 0.010528 | 0.006706 | 0.007640 | 0.004947 |

总体按实际帧和29维动作汇总，不是三个任务RMSE简单平均。末轮在线训练统计与固定最终模型完整重放的拟合定义不同。

## 8 正式闭环协议及成功判据

Teacher/Student使用相同正式原生CPU MuJoCo模型、PD参数、初始物理状态和目标。每任务各10条validation与10条独立test；Student另有同初始化noise test。每条完整3000控制周期，50Hz/60秒，不因成功或跌倒提前截短。

Student三个集合各210场；Teacher validation/test各30场。初始状态hash、目标与控制条件留在scenarios/metrics/summary。每周期先取得当前合法观测与z，再执行Student和物理substeps。轨迹分叉后，上游基于各自状态选择的动态z可不同。

动作误差使用Student当前实际状态和相同z查询Teacher raw_action，不是比较独立Teacher/Student轨迹相同时间步的动作。Kick Student保留原Oracle guard；quiet/stand查询复用pre-step编码，GRU每周期只更新一次。没有把无guard Student与有guard Teacher当相同执行器。

| 指标 | 实际判据 |
| --- | --- |
| Push | XY距离≤0.40m，箱速≤0.08m/s，lift≤0.15m，upright≥0.80，连续25步且当前未跌倒 |
| Kick | PushController窗口，XY距离≤0.20m，其余速度/lift/upright和25步相同 |
| Carry | 严格3D目标距离<0.195m，箱速≤0.15m/s，upright≥0.90，连续10步 |
| fall | root height<0.30m，或pelvis-up<0.20且root<0.50m |
| final success | 末时刻仍满足严格连续物理窗口 |
| ever success | 轨迹曾达到严格窗口 |
| fall标记 | 轨迹曾触发跌倒predicate，可与末帧恢复状态不同 |

Carry距离为XY与高度误差组合的3D距离，其他任务为XY。进入complete等controller phase不代替物理成功。

### 8.1 干净test完成数

| 策略 | Push final/ever/fall | Carry final/ever/fall | Kick final/ever/fall |
| --- | --- | --- | --- |
| Teacher | 8/10 / 10/10 / 0/10 | 10/10 / 10/10 / 0/10 | 6/10 / 7/10 / 0/10 |
| baseline270 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 |
| depth_aug270 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 |
| counterfactual270 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 |
| feature270 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 |
| fb_value270 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 |
| counterfactual360 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 |
| counterfactual_fb360 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 | 0/10 / 0/10 / 10/10 |

### 8.2 干净test动作误差与失败时刻

RMSE为各Student访问状态的同状态同z比较，状态分布不同，不能仅凭误差排序控制能力。first fall为该任务已记录首次跌倒时间的中位数；Teacher未跌倒记—。

| 任务 | 策略 | 动作RMSE | 动作MAE | 末目标距离m | 首次跌倒中位秒 |
| --- | --- | --- | --- | --- | --- |
| push_box | Teacher | — | — | 0.3034 | — |
| push_box | baseline270 | 0.343429 | 0.259258 | 1.8250 | 3.27 |
| push_box | depth_aug270 | 0.395132 | 0.309254 | 1.6966 | 2.75 |
| push_box | counterfactual270 | 0.286654 | 0.210695 | 1.9285 | 4.64 |
| push_box | feature270 | 0.315882 | 0.208610 | 1.8405 | 3.18 |
| push_box | fb_value270 | 0.434772 | 0.332592 | 1.8067 | 1.68 |
| push_box | counterfactual360 | 0.253463 | 0.176582 | 1.5748 | 6.13 |
| push_box | counterfactual_fb360 | 0.306396 | 0.223701 | 1.8192 | 3.13 |
| carry_box | Teacher | — | — | 0.1076 | — |
| carry_box | baseline270 | 0.368267 | 0.281071 | 1.4703 | 4.33 |
| carry_box | depth_aug270 | 0.360883 | 0.271055 | 1.6405 | 4.14 |
| carry_box | counterfactual270 | 0.329689 | 0.245427 | 1.9939 | 3.91 |
| carry_box | feature270 | 0.362554 | 0.252071 | 2.2829 | 3.44 |
| carry_box | fb_value270 | 0.404023 | 0.310764 | 1.4978 | 1.65 |
| carry_box | counterfactual360 | 0.260880 | 0.181517 | 1.6448 | 4.52 |
| carry_box | counterfactual_fb360 | 0.303703 | 0.224976 | 1.5622 | 3.55 |
| kick_box | Teacher | — | — | 0.2338 | — |
| kick_box | baseline270 | 0.363414 | 0.278669 | 1.9746 | 3.20 |
| kick_box | depth_aug270 | 0.408770 | 0.324129 | 1.9238 | 3.16 |
| kick_box | counterfactual270 | 0.299227 | 0.215435 | 2.0318 | 4.41 |
| kick_box | feature270 | 0.309585 | 0.203785 | 2.0314 | 3.36 |
| kick_box | fb_value270 | 0.430813 | 0.331257 | 2.0427 | 1.76 |
| kick_box | counterfactual360 | 0.267746 | 0.192018 | 2.0724 | 4.20 |
| kick_box | counterfactual_fb360 | 0.273602 | 0.192329 | 1.9980 | 3.77 |

### 8.3 Validation与noise test

七组Student在这两个集合中每任务均final0/10、ever0/10、fall10/10；每方法每集合合计0/30成功、30/30跌倒。Teacher没有单独noise test，未测值不能写成0。

| Teacher validation | final | ever | fall |
| --- | --- | --- | --- |
| push_box | 9/10 | 10/10 | 0/10 |
| carry_box | 10/10 | 10/10 | 0/10 |
| kick_box | 6/10 | 8/10 | 0/10 |

![任务成功与跌倒](../../runs/student_ablation_v1/delivery_v1/task_clean_noise_success_fall.png)

noise目录内部分历史metrics的split字段写test，但目录、sensor_perturbation标记及最终CSV均区分test_sensor_noise。本报告按真实来源区分，不修改历史文件。

## 9 多行为闭环评价

三类各10条件，Teacher+7组共240条，每条1500周期/30秒。仍用正式世界、箱子置远处；主要指标不是箱子任务成功。

| family | 策略 | 末1秒直立率均值 | 机器人XY位移m | 箱子XY位移m | 恢复时间s | 同状态Teacher动作MSE |
| --- | --- | --- | --- | --- | --- | --- |
| locomotion | Teacher | 1.000 | 6.790 | 0.0006 | — | — |
| locomotion | baseline270 | 0.000 | 0.962 | 0.0006 | — | 0.418100 |
| locomotion | depth_aug270 | 0.000 | 1.205 | 0.0006 | — | 0.215289 |
| locomotion | counterfactual270 | 0.000 | 1.611 | 0.0006 | — | 0.143409 |
| locomotion | feature270 | 0.000 | 1.988 | 0.0006 | — | 0.163472 |
| locomotion | fb_value270 | 0.000 | 1.259 | 0.0006 | — | 0.191947 |
| locomotion | counterfactual360 | 0.000 | 2.678 | 0.0006 | — | 0.100694 |
| locomotion | counterfactual_fb360 | 0.000 | 6.024 | 0.0006 | — | 0.060999 |
| recovery | Teacher | 0.600 | 2.857 | 0.0006 | 2.008 | — |
| recovery | baseline270 | 0.000 | 1.604 | 0.0006 | — | 0.163919 |
| recovery | depth_aug270 | 0.000 | 1.197 | 0.0006 | — | 0.152512 |
| recovery | counterfactual270 | 0.000 | 1.614 | 0.0006 | — | 0.091723 |
| recovery | feature270 | 0.000 | 1.292 | 0.0006 | — | 0.112633 |
| recovery | fb_value270 | 0.000 | 0.708 | 0.0006 | — | 0.126506 |
| recovery | counterfactual360 | 0.000 | 0.482 | 0.0006 | — | 0.057079 |
| recovery | counterfactual_fb360 | 0.000 | 1.738 | 0.0006 | — | 0.091514 |
| switching | Teacher | 0.900 | 4.160 | 0.0006 | — | — |
| switching | baseline270 | 0.000 | 0.967 | 0.0006 | — | 0.418386 |
| switching | depth_aug270 | 0.000 | 1.245 | 0.0006 | — | 0.202699 |
| switching | counterfactual270 | 0.000 | 1.621 | 0.0006 | — | 0.148572 |
| switching | feature270 | 0.000 | 1.810 | 0.0006 | — | 0.166668 |
| switching | fb_value270 | 0.000 | 1.259 | 0.0006 | — | 0.192624 |
| switching | counterfactual360 | 0.000 | 2.678 | 0.0006 | — | 0.100691 |
| switching | counterfactual_fb360 | 0.000 | 2.685 | 0.0923 | — | 0.068194 |

Teacher三个family的末1秒直立率为1.0、0.6、0.9；所有Student均0。Student恢复时间为空表示没达到连续50帧直立窗口，不是0秒恢复。Recovery包含显式姿态/物理干预，不等价于真机自然受推；上层恢复判断仍有Oracle，B不代表完整BFM能力。

B HDF5生成时按family/policy隔离，避免编号竞态，包含condition_index、逐帧z、执行动作与数据角色；其HDF5和逐帧trace随后按用户授权清理，汇总结果、记录语义和哈希保留。Student raw_action当时为执行输出，不是DAgger Teacher标签。

B恢复时间仅对达到恢复窗口的样本计算均值，未恢复样本不当0秒。历史final_metrics.csv预置表头mean_recovery_after_forced_fall_s与JSON行键recovery_after_forced_fall_s不一致，使该CSV列留空；本报告恢复时间读取final_metrics.json及B原始结果。原CSV及其SHA保持原样，此问题属于输出字段遗漏，不改变闭环执行或成功/跌倒统计。

## 10 独立Goal z响应

三条独立参考seed7340000/7340100/7340200，frame500导出256维canonical Goal z，norm=16，只供评价。固定同一状态及Student因果历史，每方法每任务选60时刻，七方法共1260次method-frame检查；不推进物理或额外GRU。

Teacher原raw_action重放最大abs误差为0，Teacher动作差近零而排除的样本为0。Goal-z未加入训练bank，但不宣称物理状态空间互斥。

| 方法 | 原z MSE | Goal z MSE | 动作差MSE | Student ΔL2 | Teacher ΔL2 | 动作差cosine |
| --- | --- | --- | --- | --- | --- | --- |
| baseline270 | 0.000324 | 0.006210 | 0.006619 | 0.293061 | 0.447438 | 0.411154 |
| depth_aug270 | 0.000231 | 0.005767 | 0.006118 | 0.260752 | 0.447438 | 0.443471 |
| counterfactual270 | 0.000260 | 0.006569 | 0.006831 | 0.249138 | 0.447438 | 0.437150 |
| feature270 | 0.000343 | 0.009300 | 0.009622 | 0.171131 | 0.447438 | 0.023356 |
| fb_value270 | 0.000363 | 0.007264 | 0.007623 | 0.152314 | 0.447438 | 0.318214 |
| counterfactual360 | 0.000363 | 0.006484 | 0.006780 | 0.286869 | 0.447438 | 0.495577 |
| counterfactual_fb360 | 0.000356 | 0.005515 | 0.005853 | 0.248815 | 0.447438 | 0.407435 |

这是固定状态的条件动作诊断，不是反事实物理rollout、可部署调度器或行为泛化证明。非零z响应不能替代对应行为的真实闭环；仅3个Goal条件与单次训练seed也不足以证明整个潜空间泛化。

## 11 静态失败案例与视频记录

以下为真实评价固定首个条件的静态帧，不是生成示意图或按结果挑选的最佳场景。

![Push约3秒](../../runs/student_ablation_v1/delivery_v1/task_preview.png)

![Locomotion约3秒](../../runs/student_ablation_v1/delivery_v1/behavior_preview.png)

图中final/ever/fall是整条轨迹的任务标记，phase/mode/time对应记录时刻。B图final/ever仍是原箱子任务字段，不能用箱子final=0解释Teacher步行失败；B应读取直立/恢复指标。

交付时实际生成8个MP4，25FPS、1728×624。三个任务各1500帧/60秒，拼接4500帧/180秒；三个B各750帧/30秒，拼接2250帧/90秒。生成时实际解码检查帧数并核对SHA，随后按清理授权删除。

官方capture_accumulator初始1.0产生额外control1帧，因此来源任务1501帧、B751帧。合成只跳过额外初帧：source frame i+1对应CSV row 2i+1、control step2i+2，时刻0.02+i/25，包含最终周期，phase标为phase_before。没有截短物理执行。

视频现在不再存在；保留四张PNG及video_source_manifest作为历史身份/帧数记录。旧视频路径缺失是授权清理结果，不是未完成交付。

## 12 已解决问题与未知根因

| 事件 | 处理与边界 |
| --- | --- |
| 采集OOM/EGL framebuffer错误 | 对指定失败场景恢复/重跑，最终只计完整有效episode |
| batch512原标签重放 | max abs约1.06096268e-5略超1e-5，原标签改batch1精确重放，CF仍批量，不放宽标准 |
| GPU争用/迁移 | 完整checkpoint保留AdamW与历史续训，阶段/设备记录，不换旧轮次模型 |
| baseline270拟合OOM | 换可用4090D执行同一最终模型的完整270条training-set fitting |
| latent loader provenance | 启动前修正到agents/load_utils.py，神经计算未改变 |
| B candidate结构 | 读取实际case candidate，未修改实验指标 |
| 源视频额外首帧 | 按真实循环和帧数对齐，未改变源轨迹/指标 |
| noise split历史字段 | 以目录/perturbation/最终CSV明确区分，保留原metrics |

证据仅支持：训练Loss达到数值平台、训练集拟合低、独立闭环全失败。静态核对和标签重放不能排除部署观测、历史、动作接口或闭环状态分布方面的问题，具体原因尚未定位。

没有用独立轨迹相同时间步的动作差冒充同状态误差，也没有宣称做过Student失败后完整Teacher状态接管实验。本轮不将更多轮数、直接PPO或固定z表现写成已验证解决办法。单seed、每任务10个条件限制结论范围，不能宣称统计显著算法优劣、论文新颖性或真机能力。

## 13 清理及保留资源

第一次归档清理学生权重、实验MP4和原始stdout/stderr。随后用户明确授权清理评估HDF5与逐帧trace；第二次仅处理evaluation、behavior_eval_b_v1和旧validation目录中的HDF5、rollout/session CSV及student NPZ，没有重新执行或重建轨迹。

| 远端累计已清理 | 文件数 | 逻辑字节 | 物理GiB |
| --- | --- | --- | --- |
| student_weights | 288 | 128948729378 | 120.094460 |
| experiment_videos | 59 | 96479879 | 0.089958 |
| raw_runtime_logs | 1540 | 11884326 | 0.014645 |
| evaluation_hdf5 | 240 | 2420553804 | 2.254902 |
| evaluation_frame_csv | 990 | 2212774821 | 2.064472 |
| evaluation_student_frame_npz | 900 | 978671403 | 0.913143 |

第二次清理新增释放5618372608 B（5.233 GiB）；累计删除文件原占用134681133056 B（125.432 GiB）。第一次移除44个空目录，第二次移除51个空HDF5子目录。本机两个视频26673348 B已在第一次清理删除。Python临时缓存候选为0。

采集侧363份逐帧CSV随原始Teacher数据保留。两次清理都未触及ibfm/data；第二次操作前后全数据目录的路径/size/mtime/inode/nlink元数据指纹一致。指纹不是文件内容SHA，完整清理路径与状态见同目录cleanup JSON。

| 当前保留类别 | 主项目相对路径 | 物理GiB |
| --- | --- | --- |
| teacher_tasks90 | ibfm/data/ibfm_teacher_90_episodes | 1.5960 |
| teacher_tasks180 | ibfm/data/ibfm_teacher_180_episodes | 3.2327 |
| teacher_behavior90 | ibfm/data/ibfm_teacher_behavior_90_episodes | 1.9447 |
| goal_reference3 | ibfm/data/ibfm_goal_reference_3_episodes | 0.1292 |
| counterfactual270 | ibfm/data/ibfm_teacher_counterfactual_270_k4 | 1.7098 |
| counterfactual360 | ibfm/data/ibfm_teacher_counterfactual_360_k4 | 2.2856 |
| experiment_records_and_collection_csv | ibfm/runs/student_ablation_v1 | 0.5177 |
| official_motion_resources | ibfm/cache/motion_data | 0.3462 |

上表只列本实验归集资源，不含原主项目Replay Buffer1等其他共享资源。原CF分片HDF5全部在主CF360找到同SHA，未保留重复数据；分片manifest保留。评估目录保留指标、summary、协议和场景，不含已清理的评估HDF5/CSV/NPZ。

Teacher原checkpoint、共享venv、官方motion资源、所有训练用原始/CF HDF5、Goal参考、采集侧CSV、评估summary/scenes、latent条件、版本快照、命令台账与指标保留。cache/motion_data是运动资产，不按名字误删。原项目官方示例视频不属本实验清理范围。

删除学生权重前逐个核对7个final SHA与accepted，读取completed_epoch、model/training config、episode路径、源码/Teacher哈希及AdamW步数到archive_training_metadata.json。history与final_metrics逐项一致，保存引用和SHA；模型张量与optimizer状态未保留。该审计JSON的Box无穷上下界用inf/-inf字符串明确编码，不是可加载checkpoint。

final_metrics.csv/json、拟合统计、Goal-z诊断CSV/JSON、B汇总JSON/JSONL、commands.jsonl、resource_events.jsonl和四张PNG仍属于归档证据。历史manifest中的HDF5/CSV/NPZ路径现在可能指向已清理文件，这是本次授权清理的结果，不表示指标被重新生成或数据未曾完成。

## 14 源码与证据索引

- [完整指标CSV](../../runs/student_ablation_v1/delivery_v1/final_metrics.csv)，142条数据记录（另含表头）。
- [完整指标JSON](../../runs/student_ablation_v1/delivery_v1/final_metrics.json)，含360轮history及来源manifest。
- [平台标准结果](../../runs/student_ablation_v1/convergence_review_epoch0360.json)。
- [模型配置与训练元数据](../../runs/student_ablation_v1/archive_training_metadata.json)。
- [协议](../../runs/student_ablation_v1/protocol_v1.json)与[最终选择](../../runs/student_ablation_v1/evaluation/selection_name.json)。
- [Goal z逐样本CSV](../../runs/student_ablation_v1/z_diagnostic/evaluate_latent_response_v1.csv)。
- [清理明细](Student_Distillation_Ablation_20261211_cleanup.json)。

| 源码（ibfm相对路径） | 实际功能 |
| --- | --- |
| humanoidverse/agents/student.py:52–122 | 严格继承Actor，重建合法观测及固定normalizer |
| humanoidverse/agents/student.py:124–196 | encode/action_from_encoding/forward，共享真实GRU记忆的动态z路径 |
| humanoidverse/agents/buffers/student_dataset.py | StudentDataset，原始/CF标签与合法输入 |
| humanoidverse/train_student_bc.py:166–192,233–338 | Q缓存、TBPTT、BC/CF/feature/FB及有效帧汇总 |
| humanoidverse/agents/student_distillation.py:35–101 | FrozenTeacher动作、特征与动作可导价值查询 |
| humanoidverse/agents/fb/agent.py:343–358 | 两两绝对分歧悲观价值 |
| scripts/prepare_student_distillation.py:143–188,217–257 | 原标签重放、训练z bank与CF标签 |
| humanoidverse/student_rollout.py:186–280 | 同状态同z比较、成功、跌倒及动态z记录 |
| humanoidverse/agents/buffers/object_state.py:230–269 | 严格物理成功窗口 |
| runs/student_ablation_v1/execute_evaluation_v1.py | 固定scenario与原任务launcher配对评价 |
| runs/student_ablation_v1/behavior_eval_b_v1/run_behavior_eval_b.py | B调度、HDF5隔离与行为指标 |
| runs/student_ablation_v1/evaluate_latent_response_v1.py | 固定因果历史的独立Goal-z响应 |
| runs/student_ablation_v1/prepare_delivery_v1.py | 汇总、三视角合成、帧对齐和来源记录 |
| tasks/*/controller_snapshot/carry_phased_sim2sim.py | Push/Kick正式控制loop接入Student |
| tasks/common/controller_snapshot/carry_base/controller_snapshot/carry_phased_sim2sim.py | Carry正式loop接入Student |

## 15 哈希和后续复现边界

Teacher复合checkpoint SHA256：97f0191fbc1f31481400b29cef3936a43b1138d39dd655d68136bbad829079aa，原权重保留。下表为已删除学生权重的历史身份。

| 方法 | epoch | 删除前SHA256 |
| --- | --- | --- |
| baseline270 | 360 | 0a581cab92d0c53c308f6a4aaa84e7c132647750b12b54a430037f0ef58fc0ab |
| depth_aug270 | 360 | 6e5c0bc5e46cdc58bd7e762060ba23473d92bdb7c55930e84ea5e219738544a0 |
| counterfactual270 | 360 | 0ee15573d048e4c9262fcf9e2255a4c4e12cc7d937ad5e78ee8320b166e2f02a |
| feature270 | 360 | b8ccdb53b3a402c30658a4b06052d494b6dde39908236d144592557660310f2e |
| fb_value270 | 360 | 07b98a089f4ee1711ba0457dd55340eaccf28e81bd89cec600608dbf634ffe6a |
| counterfactual360 | 360 | e46dbf26e1757b69554c279adf4d179ac98dd690b4fc629818ada1dbe86b3431 |
| counterfactual_fb360 | 360 | 153398b7198029023fc4d7d15edc5511ea8727eff891b746c11bf8f31d3cf504 |

| 证据文件 | SHA256 |
| --- | --- |
| delivery_v1/final_metrics.json | aea9b5778b966628029301efed95fa49f08bb6a11f53560c7fe234516e5e6045 |
| delivery_v1/final_metrics.csv | 89856bb1bd151f46c6386aeb41261c7f749816c98fc8302dad07b297780f4468 |
| evaluation/selection_name.json | dd23f6d7b222d9b8bf62de128a8d5615b2e93f0bddd3145ed8eefaa32d49c91a |
| z_diagnostic/evaluate_latent_response_v1.json | e7ddd8330fd1eff5830984cf2cf079bf941231324fe5ef45ed565e9ece040eb4 |
| archive_training_metadata.json | 32d930687627bf9f576b9aec6c8fe7e2f3b59a5bc0998f2e8c1a119149bfe5d8 |

历史命令见commands.jsonl，阶段续训与迁移来源见training_continuation计划、source_version和resource_events；它们是执行记录，不是本轮重新运行的任务。

今后重新采集或使用保留训练数据时须保持data_role与Teacher/Student动作语义；历史eval HDF5现已清理，其动作语义仍应按本报告理解。恢复旧Student必须重新训练；旧checkpoint、视频及评估HDF5/CSV/NPZ路径为有清理记录的历史引用。运行期版本、设备竞争、batch形状和浮点舍入意味着不保证逐比特重建删除的模型。

本次归档没有启动新训练、仿真、前后向、闭环实验或依赖安装。后续实验保持停止，等待人工检查和明确指令。

## 16 临时工作区归并到主仓库

2026年12月11日按用户要求移除独立临时克隆，有用资源归集到主项目。没有新建worktree或另一个Student工程，没有切换或覆盖当前活跃分支。

- 主仓库：/data/zhuobuzhen/I-BFM-Code。
- 当前活跃分支仍为experiment/student-distillation-ablation，HEAD仍为14028bb24b3c05a239943aadb7464d8904f6c132，暂存区内容保持不变。
- b0d6ae4、3d50758、6720a5b已导入同一主仓库archive/student-s4-ablation-20261211分支，再追加归并说明提交。两条开发线的student.py与train_student_bc.py不同，未用旧代码覆盖当前实现；第14节行号指归档版本。
- 原临时路径/data/zhuobuzhen/I-BFM-Code-student-ablation已删除。4693个实验记录文件原地移至主runs/student_ablation_v1，保留inode、size与mtime。
- 查看旧源码可用git show archive/student-s4-ablation-20261211:ibfm/humanoidverse/agents/student.py，无需另建工作区。
- 主目录可读报告和清理清单位于runs/student_ablation_v1；Git版本在归档分支docs/archive，两处相对指标/图片链接均有效。

| 执行期旧目录 | 主项目当前目录 | 实际核对 |
| --- | --- | --- |
| ibfm_teacher_tasks_270_v1 | ibfm_teacher_90_episodes + ibfm_teacher_180_episodes | 同task编号0–29/30–89分组，270对HDF5完整SHA一致 |
| ibfm_teacher_behavior_90_v1 | ibfm_teacher_behavior_90_episodes | 90对HDF5完整SHA一致 |
| ibfm_goal_reference_3_v1 | ibfm_goal_reference_3_episodes | 3对HDF5完整SHA一致 |
| student_tasks270_cf4_v1 | ibfm_teacher_counterfactual_270_k4 | 272个文件完整SHA一致，含271个HDF5 |
| student_tasks270_behavior90_cf4_v1 | ibfm_teacher_counterfactual_360_k4 | 362个文件完整SHA一致，含361个HDF5 |
| student_tasks270_behavior90_cf4_v1_shards | 主CF360完整集合 | 366个分片HDF5找到同SHA，只保留分片manifest |

原270集collection_manifest与独有/原始场景文本保存在runs/student_ablation_v1/provenance。主目录已有一份完整训练/CF数据，未再复制一套；HDF5与CF内容未修改。历史路径字段保留原值，当前路径按resource_inventory和workspace_migration映射。

主目录另有12个早期100/200轮Student快照副本，原清单来源均为这七组实验。逐个核对大小与SHA后清理，原占用5385129984字节（5.015GiB）；对应源码版本在归集目录，重复快照目录删除。Teacher、BFM-Zero、Replay Buffer1与官方motion/ONNX保留。

修复主90/180数据的90个robot_config.yaml：原xml_path仍使用拆分前旧目录名，现只改为同目录实际XML路径。不改HDF5、CF标签或场景数值参数。这是后置资源整理问题，不作为此前临时项目闭环失败原因。

临时模型/环境符号链接只移除链接本身，主Teacher和共享LLM-BFM-bfm0lp环境保留；主.venv补到现有共享环境，没有安装依赖。关闭的5个student_ablation_*会话均是本实验临时目录空闲shell，其余用户/项目会话保留。

完整哈希、路径修复及迁移记录见[迁移清单](../../runs/student_ablation_v1/workspace_migration_20261211.json)。LFS对象存在跨仓库硬链接，目录du不可直接相加当唯一物理占用；磁盘空闲变化还受并发任务影响。

采集侧363份旁路CSV约464MiB继续保留，不参与HDF5 Dataset读取，可后续单独选择清理。本轮没有追加采集、训练、仿真或模型测试。

## 17 采集 CSV 与运行目录副本清理

2026年12月11日经用户确认继续清理：采集侧363份旁路CSV已删除，文件总长度485,485,170字节、原分配空间486,551,552字节（约464MiB）。保留的原始HDF5和反事实标签未修改。

主项目runs/student_ablation_v1的运行目录副本也已删除。需要的源码、版本快照、报告、最终指标、聚合cases、实验协议和完整provenance仍保存在同一仓库archive/student-s4-ablation-20261211分支。未额外归档可生成的逐episode场景、中间摘要和重复运行副本；当前训练数据不依赖这些运行文件。此次移除目录在删除前共4520个文件，原分配空间61198336字节。

本文及其相对图片/指标链接以该归档分支的Git树为准，不再表示当前活跃工作区中存在实体runs目录。无需切换分支即可读取报告：

git show archive/student-s4-ablation-20261211:ibfm/docs/archive/Student_Distillation_Ablation_20261211.md

迁移与此次清理记录同样归档在该分支的ibfm/runs/student_ablation_v1/workspace_migration_20261211.json。当前活跃分支、HEAD、代码和暂存区均保持不变；未推送远程。

行为90条不是Push/Carry/Kick各30条：它们全部复用Push场景与launcher，因此HDF5的task字段及存储目录均为push_box。真正的behavior_family是locomotion、recovery、switching，各30条、每条1500控制步，总135,000帧。Recovery使用计划注入的倒地姿态，不等同于自然碰撞恢复。任务270条与行为90条分开保留，目录和HDF5未重命名。
