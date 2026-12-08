# Dynamic Z Closed Loop Report

日期：2026-12-08，Asia/Shanghai。分支：`experiment/behavior-z-student-20261207`。本轮没有重训、修改 Student 结构、执行 PPO 或推送远程。

后续清理说明：按用户要求，已清除错误固定 z 路线和 smoke/临时验证产物，仅保留 `dynamic_z_v061/formal` 的正式 train/val 结果。本文记录的验证历史不再作为需保留的临时文件清单；当前正式进展以 `Dynamic_Z_DAgger_Round1_Report.md` 为准。

**已真实执行动态 z 闭环。正式六个配对场景中，Teacher 最终成功 5/6，Student 成功 2/6：Student 的两个 Push 场景成功，Carry 和 Kick 各两个场景均失败。** 这是 Teacher 特权在线技能调度下的 Student 测试，不能称为整个系统的非特权部署结果。

## 版本、机器与 checkpoint

| 提交 | 实际内容 |
|---|---|
| `01bc71b17b3fde81936b486940c3565d9824a317` | 四类 ZProvider、原任务在线控制器、逐帧 trace、Kick guard、动态 DAgger 数据接口。初始闭环使用 HDF float32 位姿重建，保留为 debug 结果。 |
| `9729e004a368628eb288519bf08eb334f794d1c3` | 复用原始 reset 和 motion cache，保留高精度初值；隔离 Carry reset 环境。**本报告正式闭环、原始 run 对照和最终 DAgger smoke 的实测版本。** |
| `aad72fa7746e22c6eee76ea267484a5e73b070be` | 加强预留非特权调度接口：不读取 scene/reset metadata，不接收仿真 metrics/directions；Teacher 同 z 标签查询置于该接口之外。通过独立接口检查，未改变 Oracle 调度算法。 |

实际运行服务器：`nuaa@100.111.128.63`，NVIDIA RTX A5000 GPU 0；PyTorch `2.7.1+cu126`，MuJoCo `3.8.1`。物理仿真为原生 CPU MuJoCo，网络使用 CUDA，D435i 使用 EGL 和同一份正式任务 MjModel/MjData。没有独立机器人渲染场景。

优先检查的 4090 使用指定 `hust-connect-isolated`。后续连接实际出现 `Connection timed out during banner exchange`，必要 checkpoint 迁移尝试停止，正式实验改用 A5000 本地已有资产。没有修改 SSH、VPN、驱动配置。

执行目录：`/home/nuaa/zbz/LLM-BFM-behavior-z-20261207/ibfm`。原项目 `/home/nuaa/zbz/I-BFM-Code` 保持原分支和工作区状态。

Student：`runs/behavior_z/oracle_transfer_v031/best.pt`，200,047,437 bytes；SHA-256：

```text
d8559ab7f0a0a98f36db70eed2672a4919e1610cdff195e03d85713e7d6c2f4d
```

沿用原最佳权重：最佳 epoch 161，训练于 epoch 176 早停；已有独立 Test RMSE `0.0178172663`。本轮没有再次训练或用 test 选择参数。

Teacher：`/home/nuaa/zbz/I-BFM-Code/checkpoints/ibfm-166m/model/model.safetensors`；原权重 SHA-256：

```text
25b0d98c83f059289e97a3634cd04dd211dafb674c341e783fd86cb1ffd41cd9
```

共享 rollout 的 TeacherQuery 加载完整的 Actor、Backward 和对应 normalizer 子集，并调用官方 `act()`；另外实际执行原任务 `run()` 的完整 Teacher loader，做了下文的逐帧等价核查。

## 运行协议与观测边界

Teacher 保持 `p_t = LOGO(B_T(s_t_priv), z_t)`、`a_t = Actor_T(obs_t_priv, p_t)`。Student 保持已有模型，canonical z 直接进入原 Actor 的 `embed_z`，没有在线 Backward/LOGO。`student/model.py` 未修改。

Student 实际输入只有深度、本体 `state[:64]`、上一周期**最终执行的 normalized current_action**、原本体 history、canonical z 和外部 command。34 维旧物体 context 在 Student 内仍按已有实现置 raw zero。没有把 phase/mode、物体真值、privileged_state 或 Teacher prompt 传给 Student。此 checkpoint 的 `use_command=False`，本轮未临时开启 command 分支。

每周期顺序：

```python
# 当前 pre-control 深度/本体/上一实际动作/本体历史
policy_obs, z, mode = provider.select(step, current_observation_and_metrics)
student_action, hidden = student(legal_obs, z, command, hidden=hidden)
# 保留原 normalize/clip、可选 Kick guard、q_target、PD 和四个物理子步
provider.update(post_physics_metrics, goal_height=...)
```

控制周期 `0.02 s`；四个 `0.005 s` 物理子步。动作域为 raw action 29D → `clip(5*raw_action,-5,5)` → 原关节 target_scale/限位 → 原 Kp/Kd/effort 裁剪。history 使用官方 ActorObservation，返回旧 history 后再推入当前观测。

每帧只调用一次在线技能选择；控制器 reset/latent/update 使用原任务 wrapper、参数和内部状态。z 改变不重置 GRU。诊断用 alternate-z/quiet-action 查询从相同 pre-step hidden 出发，返回的 hidden 被丢弃；live hidden 每周期推进一次。物理 reset/非有限状态切断 episode。

| Provider | 实际行为与边界 |
|---|---|
| `teacher_oracle_dynamic` | 在 **Student 当前物理状态**上调用原高层 controller，使用当前 metrics 选择/混合 z，明确为 privileged oracle。未读取训练 HDF 的 phase/mode 做在线决策。 |
| `recorded_dynamic` | 严格逐帧读取 `actions/z[t]`，不循环、不重复末帧；只做对齐诊断。实际完成 Push 10-step 接口检查，未计入正式任务成绩。 |
| `fixed_reward_z` | 保留历史对照入口，本轮未新增固定 z 实验，也未用其成功率作为主路线门槛。 |
| `nonprivileged_dynamic` | 预留 selector callback；只接收合法 observation、command、step、previous_z。无 callback 会明确报错。没有实现可部署任务技能调度器。 |

非特权接口检查用“任何访问都会抛错”的 scene/reset 对象运行通过，selector 支持两次不同 z、只 reset 一次；没有隐式回退到 Oracle。该检查是接口隔离检查，不是部署能力测试。

## 正式条件与闭环结果

先使用训练初始条件调试，再执行预先选定的各任务第一个 val 条件。val 来自原有划分，也曾用于 BC checkpoint 选择；这里没有用其闭环结果选择模型或控制参数，不把它称作全新独立 test。

| 任务 | train episode / seed | val episode / seed |
|---|---|---|
| Push | `000007` / `166559751` | `000027` / `166559771` |
| Carry | `000015` / `166559759`，目标高度 0.55 m | `000014` / `166559758`，目标高度 0.75 m |
| Kick | `000005` / `166559749` | `000010` / `166559754` |

每条正式 rollout **实际执行 3000 控制周期 / 60 s 仿真时间**，termination_reason 均为 `max_steps`。六对 T0/S1 的初始 qpos/qvel 哈希、完整 physics_identity、场景参数完全相同。T0 与 S1 的 z 序列允许不同：同一个在线控制器根据各自当前状态作决策。

成功使用原 `ObjectStateRecorder.update_success()` 的物理持续窗口：Push/Kick 还要求速度、lift、upright、未摔倒及连续 25 步；Carry 为严格 3D 误差、速度、upright 和连续 10 步。没有用 phase 或 ever_completed 代替成功。

表中“末距”是世界 XY 目标距离；Carry 还要满足高度相关的 3D 判据。

| 条件 | 任务 | T0 最终/曾成功 | S1 最终/曾成功 | T0/S1 末距 m | S1 摔倒 |
|---|---|---|---|---|---|
| train | Push | 是/是 | 是/是 | 0.349248 / 0.176140 | 否 |
| train | Carry | 是/是 | 否/否 | 0.136046 / 0.681419 | 是，36.94 s |
| train | Kick | 是/是 | 否/否 | 0.089368 / 1.285413 | 否 |
| val | Push | 是/是 | 是/是 | 0.328619 / 0.146905 | 否 |
| val | Carry | 是/是 | 否/否 | 0.071096 / 0.655981 | 是，29.40 s |
| val | Kick | 否/是 | 否/否 | 0.191656 / 0.870118 | 否 |

T0 六次均未摔倒。val Kick 的 Teacher 曾达到成功窗口，末尾只有 9 个连续合格控制步，未满足 25 步；即使 phase 为 `push_direct_stop`、末距小于 0.2 m，也不能算最终成功。

这些是每任务 train/val 各一个条件的初步比较；不能据此给出大样本成功率或非特权部署泛化结论。

## 原始 run 对照与初始化错误来源

最初 `dynamic_z_v06` 从 HDF float32 state/pose 反推物理初值。它能匹配首帧 float32 观测，却不能恢复原始关节状态和自由根状态的全部精度。原 motion cache 和 `initial_conditions_json` 的高精度数据仍然存在。

修复后复用原 `_initialise_state()`、`_set_initial_box_center_height()`、`_apply_initial_lie_down()` 和初始 current_action 计算；Carry 使用实际随机 reset 高度，controller.reset 在相同环境中执行。旧 recorded_pose debug 结果完整保留，没有混入正式表。

**独立执行原始 wrapper 栈及原始 `run(args)`、完整 Teacher loader 后，六条 native T0 与六条正式 T0 的全部 3000 帧 state、z、raw_action、current_action、q_target、timestamp 逐元素相同，所有字段 max absolute difference = 0；六条最终目标距离差也全部为 0。** 因此正式比较的 T0 与原任务执行接口数值等价。

例如 train Kick：量化初值 debug 的末距为 0.316876 m、失败；原始 run 与修复后的 runtime 都成功，末距 0.0893679584 m。没有为了得到成功调整 PD、技能 latent、控制器阈值或 Student 权重。

一次新建 native Carry 对照进程因 summary 目录隔离设置顺序问题主动取消，留下 1536 步、`finalized=0` 的 episode0。它未写入默认 summary、未覆盖旧结果，已排除；重跑使用最终完整有效的 episode1。原始 90 条数据不受影响。

## z 动态变化与行为响应

统计 z 改变的阈值是相邻 canonical z 的 L2 差 `>1e-4`，包含连续 blend，不能等同于离散技能切换次数。完整变化帧号在各 JSON 的 `z_change_steps` 中，时刻为 frame×0.02 s；trace 同时保存全部 z、phase/mode。各条 z 范数约为 16。

| S1 | train z 变化次数 | val z 变化次数 | train phase 变化帧号 |
|---|---:|---:|---|
| Push | 456 | 710 | 344, 623 |
| Carry | 458 | 2049 | 79, 1856, 1964, 2287, 2665, 2781, 2856 |
| Kick | 417 | 427 | 617, 1392, 1422, 1423, 1702, 2862, 2892, 2893 |

另保存每个语义 phase 切换前后各 5 个控制周期的 z/action 变化、箱速、root height 和成功窗。六条 S1 的 hidden_reset 都只有第 0 帧。train Carry 在第 79 帧进入 lift，直到摔倒后第 1856 帧进入 get_up；val Carry 曾在第 175 帧进入 transport，随后第 1217 帧退回 lift，再进入 get_up。这些是实际 Student 访问状态下的恢复流程，未复用记录轨迹的 phase；时序曲线中的动作差同时包含状态变化，不能单独归因于 z。

在同一当前 observation、command 和克隆的 pre-step hidden 上，替换多个该任务已保存的有效 canonical latent。探针覆盖 mode 变化附近和周期采样点，不推进真实 GRU。

| 任务 | probe rows / 对比次数 | raw action RMSE 中位数 | 最大值 |
|---|---:|---:|---:|
| Push | 286 / 2116 | 0.07120 | 0.19335 |
| Carry | 115 / 621 | 0.07383 | 0.21089 |
| Kick | 193 / 974 | 0.06478 | 0.18310 |

这些数值只证明动作对 z 敏感。为检查行为，还进行了 train Push 的成对短时干预：第 450–499 周期用原 train episode7 的有效 stop latent，随后恢复动态 Oracle 调度，整条仍运行 3000 周期。

干预前 450 周期所有 state/history/last_action/z/action/q_target/物体轨迹 bit-identical；第 450 周期输入 state、history、last_action、机器人/物体位置的最大差也均为 0。该周期仅改变 z 后，raw action RMSE 为 0.06081，实际 normalized action RMSE 为 0.30405。

| 之后 1 s 的物理行为 | 正常动态 z | stop-z 干预 |
|---|---:|---:|
| 箱子平均速度 m/s | 0.41619 | 0.16161 |
| 箱子位移 m | 0.39836 | 0.11610 |
| 目标距离减少 m | 0.37884 | 0.10955 |
| 最终严格成功 | 是 | 否 |

这条配对轨迹呈现 stop 指令下运动减弱的行为响应；恢复调度后没有保持最终成功。末帧箱体侧倒：由保存的 marker quaternion 与官方 geom quaternion 合成的几何 up_z 约为 0，低于 upright 阈值 0.8，因此箱子静止且接近目标仍不算成功。干预后的状态会分叉，不能把之后所有动作差都解释为固定观测下的 z 效应，也不能把这一次结果推广为所有 latent 的语义控制能力。

## Kick guard 的影响

T0 保留原 guard 算法并查询原 Teacher quiet/stand action；S1 使用相同 guard 状态机和权重，但 quiet action 来自 Student 的同观测、同 pre-step hidden 的 stand-z 查询。该额外查询不更新 live hidden。

| 条件 | guard 修改周期数 | normalized action 改变量 RMS | 最终结果 |
|---|---:|---:|---|
| train Teacher | 70 | 0.03442 | 成功，无摔倒 |
| train Student | 490 | 0.06451 | 失败，无摔倒 |
| val Teacher | 420 | 0.12850 | 曾成功，末态失败，无摔倒 |
| val Student | 483 | 0.06733 | 失败，无摔倒 |
| train Student，guard off | 0 | 0 | 失败，26.34 s 摔倒 |

guard off 与对应 guard on 使用同一初值、checkpoint、模型和 PD。这一个对照说明 guard 对执行动作和稳定性有实质影响，未证明它能恢复 Kick 完成能力。Student quiet/stand 动作的质量也不能由主 Actor 的离线 RMSE 保证。

trace 区分 main raw_action、unguarded_current_action、最终 current_action、q_target 和 guard 权重。没有将无 guard 的 Student 当成有 guard Teacher 的等价实现。

## DAgger 接口与时序验证

新 dynamic-role sidecar 不要求 episode 内 z 恒定。保存 provider 类型/来源、逐帧 `actions/z`，Student 执行动作，Teacher 在同一 pre-control 物理状态、相同所选 z 下查询 raw action/prompt；没有第二次 FSM 选择。旧明确标注 fixed-role 的数据保留其历史契约校验。

最终 `official_reset` 下实际采集两条接口样本：Push7、Carry15，各 128 周期，共 256 帧；独立于原 HDF 保存。没有进行 DAgger optimizer/backward/training。

- manifest 收录两条有效 sidecar，进入 train-only 清单。
- B=2、chunk=17，共 8 个 TBPTT batch，256 帧全部覆盖；z/c/obs/depth 与 HDF 切片 bitwise 相等。
- `last_action[t] == current_action[t-1]` 精确成立；timestamp 间隔为 0.02 s。
- hidden 跨 chunk 传递；真实 episode 起点 reset；z 切换不 reset。
- B1/T1 单步 Student 重放全部 256 帧精确，最大动作差 0。
- packed B2/T17 重放最大动作差 **7.6055527e-5**。它未满足先前使用的 1e-5 严格数值阈值，在明确记录的 1e-4 容差内；保留这个批量计算形状差异，不改权重掩盖它。
- 仅在临时 owncopy 中验证：`finalized=0` 被拒绝；`terminated[31]` 令下一 chunk 从 32 reset；goal/relocation/forced-fall 的诊断 bit 1/2/4 不作为清空 GRU 的特权信号。原始 HDF 和真实 smoke 文件未被该边界测试修改。

## 实际修改文件

| 文件 | 关键函数/内容 |
|---|---|
| `ibfm/student/z_provider.py` | ZProvider.reset/select/update；make_z_provider；复用各任务 wrapper、controller 参数和 latent bank；四类来源边界。 |
| `ibfm/student/rollout.py` | run：官方 reset、每周期 z、合法观测/hidden、原 PD、原成功判据、完整 trace、受控 z 干预；DaggerSidecar。 |
| `ibfm/student/kick_guard.py` | KickActionGuard.apply：原 post-Actor quiet 混合和高度 guard；未修改原任务 controller。 |
| `ibfm/student/dataset.py` | _make_episode/_read_chunk/iter_tbptt_batches：逐帧 z/c、terminal 边界、padding 和 reset。 |
| `ibfm/student/train_dagger.py` | _dagger_manifest/_record：动态 provider provenance、逐帧条件、移除动态 episode 的 fixed-z 限制。 |
| `EXPERIMENT_VERSIONS.txt` | 每版本目的、实测范围、错误修复和提交记录。 |
| 本报告 | 正式结果、错误来源、命令和下一阶段判断。 |

`student/model.py`、原 Actor/Backward/LOGO、三个任务的原 controller/launcher、相机参数和 checkpoint 均未修改。

## 结果与命令位置

以下路径均相对执行目录。每条正式 JSON 对应的 `trace` 字段指向完整 HDF5：z、raw/执行动作/q_target、world 轨迹、phase/mode、success window、fall 和时间。state/action/world/timestamp 为 pre-control；trace 中 success window 及带 post 前缀的指标在该次物理推进后计算。

```text
runs/behavior_z/dynamic_z_v061/formal/
  launch.json                         # 实际执行的12条命令
  paired_result_summary.json          # 12结果与6对物理/初值一致性检查
  {train,val}/{push_box,carry_box,kick_box}/{T0,S1}.json
  {train,val}/{task}/{T0,S1}_trace/{task}/episode_*.h5
  diagnostics/{push_stop_intervention,kick_guard_off}.json
  diagnostic_launch.json
runs/behavior_z/dynamic_z_v061/
  native_runtime_equivalence.json     # 6条原始run与正式T0逐帧等价
  protected_inputs_check.json         # 原90 HDF及Student checkpoint哈希
  dagger_interface_check.json
  dagger_smoke_results/{push_box,carry_box}.json
  dagger_smoke/{task}/episode_*.h5
  nonprivileged_barrier_check.json
  switch_window_diagnostics.json      # phase切换前后各5周期；GRU不因z切换reset
runs/behavior_z/dynamic_z_v06/         # 初始debug、native原始run审计；保留
```

正式命令的代表实例（已执行；复跑请换新的 output 路径，trace 采用排他创建）：

```bash
ssh nuaa@100.111.128.63
cd /home/nuaa/zbz/LLM-BFM-behavior-z-20261207/ibfm
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export IBFM_ASSET_ROOT=/home/nuaa/zbz/I-BFM-Code/ibfm

.venv/bin/python -u -m student.rollout \
  --mode student --task push_box \
  --z-provider teacher_oracle_dynamic --initialization official_reset \
  --episode-file data/object_state_v3/push_box/episode_000007.h5 \
  --teacher-checkpoint /home/nuaa/zbz/I-BFM-Code/checkpoints/ibfm-166m \
  --student-checkpoint runs/behavior_z/oracle_transfer_v031/best.pt \
  --device cuda:0 --steps 3000 --z-probes \
  --output runs/behavior_z/dynamic_z_v061/formal/train/push_box/S1.json
```

T0 用 `--mode teacher`，保留同一 `--z-provider teacher_oracle_dynamic`、episode、初始化和物理配置，输出 `T0.json`。其余五个条件、两个诊断的逐条实际命令在上述 launch JSON 中。DAgger smoke 用同一模型/episode 参数，`--mode dagger --steps 128 --dataset-root runs/behavior_z/dynamic_z_v061/dagger_smoke`，不调用训练入口。

## 保留情况与下一阶段判断

原 90 条 HDF 的 SHA-256 全部与原 BC manifest 一致；Student best.pt 哈希不变。原项目 HEAD 仍为 `9830efd4d26f72161b8b4323f6f0a7bf276fee2a`，原工作区仍只有此前未跟踪的 replay_object_state.py/test.py；未修改 main 或该工作区。所有新结果均在隔离实验目录。

A5000 在本轮开始读取前已重启，旧 scratch/固定-z tmux 会话不存在，未发现相关运行进程。本轮没有终止、续训或重新启动这些旧任务，仅创建本轮独立闭环任务。所有正式闭环已经结束。本轮只产生本地实验提交，没有 Git push。

结论：动态 z runtime、原任务执行等价性、Student 对 z 的即时和一条物理行为响应，以及同状态同 z 的 DAgger 数据链路均已有实测。低离线误差在当前两个 Push 条件转化为有效闭环，尚不能保证 Carry/Kick。

**接口具备进入下一轮小规模 DAgger 的条件。** 后续应使用 Student 实际访问状态和同一动态 z 的 Teacher raw 标签，继续单独核查 Kick guard 的执行域。非特权技能调度器仍未实现，不能据本报告验收整体去特权部署。本轮停止于代码、验证和报告，没有启动大规模 DAgger、重训或 PPO。
