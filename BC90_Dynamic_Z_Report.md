# BC90 Dynamic-Z 正式训练与闭环结果

实验时间：2026-12-08 13:36–19:54（北京时间），约6小时19分钟。

本轮只完成从原始 I-BFM Actor 初始化的90条轨迹 BC，以及独立闭环选模和测试。没有运行 smoke、DAgger、PPO、固定 z 对照或新架构实验。没有使用旧 Student checkpoint 初始化。

## 1. 最终结论

独立测试每任务10场、每场完整3000控制周期：Teacher 最终成功22/30，Student 最终成功3/30。Student 的成功全部来自 Push；Carry 与 Kick 尚未获得稳定任务能力。低训练动作误差没有转化成接近 Teacher 的三任务闭环表现。

Student 的 Actor 不接收实时 Object Context、privileged_self、Backward、LOGO、phase/mode。上游仍是 **teacher_oracle_dynamic**，Kick guard 仍有仿真 root height/FSM 来源，因此这是有特权上游的受控比较，不是完整非特权 Agent 的部署结果。

## 2. 独立测试结果

每行10场。最终成功使用原任务严格物理成功窗口；“曾经成功”与最终成功分开。所有轨迹均运行3000控制步，终止原因均为 max_steps。

| 方法 | 任务 | 最终成功 | 曾经成功 | 出现跌倒 | 平均最终目标误差（m） |
| --- | --- | ---: | ---: | ---: | ---: |
| 原 Teacher + 原控制器 | Push | 8/10 | 9/10 | 0/10 | 0.324792 |
| BC90 Student + Oracle Dynamic-Z | Push | 3/10 | 4/10 | 0/10 | 0.582831 |
| 原 Teacher + 原控制器 | Carry | 8/10 | 9/10 | 1/10 | 0.111250 |
| BC90 Student + Oracle Dynamic-Z | Carry | 0/10 | 0/10 | 9/10 | 1.594531 |
| 原 Teacher + 原控制器 | Kick | 6/10 | 7/10 | 0/10 | 0.219317 |
| BC90 Student + Oracle Dynamic-Z | Kick | 0/10 | 1/10 | 1/10 | 0.535054 |
| 原 Teacher + 原控制器 | 合计 | 22/30（73.33%） | 25/30 | 1/30 | — |
| BC90 Student + Oracle Dynamic-Z | 合计 | 3/30（10.00%） | 5/30 | 10/30 | — |

Push/Kick 的误差为箱子到目标的 XY 距离，Carry 为 XYZ 距离；均包含失败轨迹。不同任务的距离不直接混为一个米制平均值。

Carry Student 首次跌倒时间为3.94–24.60秒，中位数7.24秒。Kick Student 有一场曾满足成功窗口，但未保持到结束；唯一跌倒发生在28.26秒。没有把阶段完成、接近目标或曾经成功计作最终成功。

## 3. 验证集与模型选择

原90条 HDF5 全部训练，不再使用旧72/9/9划分。训练前固定新验证30场、新测试30场，各任务各10场，两个 seed 集不交叠。

新场景复用原场景模型/运动初始化模板，仅重新采样物理初始条件：Push/Kick 距离0.8–1.2m、目标偏移X 1.8–2.2m/Y −0.3–0.3m；Carry 距离1.3–1.7m、初始箱高0.15–0.80m，保留各模板目标台高度。没有随机化质量、摩擦、箱子尺寸和相机。这是熟悉模型上的新初值测试，不是新物体/新几何泛化实验。

每10个 epoch 运行固定30场正式闭环。按最终成功数优先、跌倒数次之、任务阈值归一化目标误差再次之选择 checkpoint。测试只在选模结束后运行一次，没有用测试动作误差或任务结果调参。

最终选中 **epoch160**；验证结果：

| 方法 | Push最终成功 | Carry最终成功 | Kick最终成功 | 合计 | 跌倒合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teacher | 8/10 | 8/10 | 5/10 | 21/30 | 0/30 |
| 选中 Student | 6/10 | 0/10 | 0/10 | 6/30 | 11/30 |

200代的最新模型在验证中为5/30，没有替换160代模型。验证和测试的60个配对场景，初始 qpos/qvel、机器人 XML/PD/动作缩放等完整 physics_identity、成功参数及初值覆盖参数均为60/60一致。

## 4. 训练记录与收敛边界

GPU：NVIDIA RTX A5000，主机 nuaa，PyTorch2.7.1+cu126/CUDA12.6。4090连接后的权重传输不稳定，本轮没有伪称使用4090，也没有搬运原始大数据。

模型38,026,282参数，训练参数5,980,737。原 Actor 冻结；保持已有 Depth/proprio/GRU/adapter、逐帧 canonical z 直接进入 embed_z。当前基线 command conditioning 关闭。输入为深度、自身64维状态、上一实际执行动作、原 history_actor 和动态 z。

训练：batch16、chunk128、seed4728、AdamW、初始lr1e-4、weight_decay1e-5、gradient_clip1、BF16/FP32 GRU。原90条共129502帧，每个 epoch 全部使用；raw_action MSE 监督。未加入 p、物体真值、当前执行动作或 phase/mode 作为网络输入。

| 任务 | 训练轨迹 | 每代帧数 | epoch200训练MSE | 对应RMSE |
| --- | ---: | ---: | ---: | ---: |
| Push | 30 | 36223 | 2.89451e-5 | 0.005380 |
| Carry | 30 | 33942 | 8.54867e-5 | 0.009246 |
| Kick | 30 | 59337 | 4.57064e-5 | 0.006761 |
| 合计 | 90 | 129502 | 5.14444e-5 | 0.007172 |

这是训练 epoch 内的移动拟合指标，不是独立测试动作误差，也不能与旧实验的 Test RMSE 直接横向比较。新测试没有逐帧同状态 Teacher 标签；没有用不同物理轨迹上同时间步的动作差冒充蒸馏误差。

首代 MSE0.002166；最后20代均值5.26603e-5、标准差1.21127e-6，范围5.05739e-5–5.50905e-5。最终lr6.25e-6。训练数值稳定，但实际停止原因是 **达到200代上限**，completion.json 的 validation_plateau=false、budget_exhausted=true；不宣称全局最优或充分闭环收敛。160代之后40代未超过已选闭环成绩。

共完成20轮×30场选模、30场 Student 测试及60场 Teacher 基线，即690条正式完整轨迹、207万控制周期。

## 5. 动态 z 与 Kick guard

测试 Student 的逐帧 z 变化计数范围为：Push656–2129，Carry68–1505，Kick379–925。计数阈值为相邻 z 的L2差>1e-4，包含连续混合，**不是离散技能切换次数**。输入流确实动态；本轮未额外进行同状态换 z 消融，不能仅凭这些计数证明 latent 的语义利用效果。

Kick 两组均保留原 guard。Student 的 quiet/stand 动作来自 Student，Teacher 的来自 Teacher；Student quiet 查询不推进 live GRU hidden。

| 测试组 | guard修改步数/总步数 | 相对未guard执行动作的RMS变化（归一化执行动作域） |
| --- | ---: | ---: |
| Student | 3511/30000（11.70%） | 0.073528 |
| Teacher | 4078/30000（13.59%） | 0.133698 |

这些是各自轨迹上的执行修正量，不是同状态 Teacher–Student 动作误差。raw action 与最终 current_action/q_target 保持区分。

## 6. 版本、清理与产物

仅在 experiment/behavior-z-student-20261207 隔离实验分支开发，未推送 GitHub，未修改 main 的工作区或暂存内容。

- `4d70725cfc294702114fe024222a325e14351ae2`：90条全训练、独立30验证/30测试、正式任务指标选模；清理旧 DAgger trainer、旧阶段报告和运行时诊断分支。
- `570a405325e86e36dd03406d5171ea16e241c43d`：成功/跌倒率排序先 round12，消除0.4与0.4000000000000001的并列尾差；目标误差保留原精度。于完成epoch159后从latest续训，模型/数据/随机场景/优化器/调度器不变，没有重新从头训练。

实际修改主要为 student/train_bc.py、student/evaluate.py、student/rollout.py 及版本记录；删除旧 student/train_dagger.py 和旧 Dynamic_Z_Closed_Loop_Report.md。未修改原 Actor、Backward、LOGO、controller、原90条数据或 Teacher 权重。

旧 dynamic_z_v061、g3_dagger_r1 和 smoke/临时产物已清出活动阶段。旧正确 oracle_transfer_v031 仅归档在 runs/archive/pre_bc90_20261208，不用于本轮训练；清理清单位于新 run 的 cleanup_manifest.json。本机旧传输 bundle/临时副本移至 archive/retired-temp-20261208；原G1数据可视化保留。

服务端全部产物根目录：

`/home/nuaa/zbz/I-BFM-Code/ibfm/runs/bc90_dynamic_20261208`

- `training/best.pt`：epoch160，SHA256 `dc60f5ed0c3e0300f939d048c297e6487e54ba3f62cab2868ba1404b6019f095`。
- `training/latest.pt`：epoch200；`training/metrics.jsonl`、`completion.json`、`run.json`、`resumes.jsonl`：实际训练和恢复记录。
- `training/closed_loop_val/epoch_0010`…`epoch_0200`：所有正式选模轨迹。
- `final_student_test/summary.json`、`teacher_val/summary.json`、`teacher_test/summary.json`：正式汇总；各case目录包含日志、完整动态 z/动作/世界状态 HDF trace。
- `scenarios.json` 和 `scenarios/`：冻结的实际初值及 seed。
- `launch_formal.sh`、`launch_resume_formal.sh`：实际完整训练及后续评估命令。
- `final_metrics.json`：本报告机器可读指标。

验证临时 checkpoint 在评估后写入新的 best_score 等元数据再保存 best.pt，故验证摘要的临时文件SHA与最终best.pt的文件SHA不同；该过程没有optimizer step，不代表评估后追加训练。

Teacher原始权重SHA256：`25b0d98c83f059289e97a3634cd04dd211dafb674c341e783fd86cb1ffd41cd9`。
场景manifest SHA256：`d7bc5cd1f4eef4ad8bf41a69e261051d91e120d46d54e765ca72b01afd92842f`。

本轮在此停止。未启动下一轮 DAgger/PPO；每任务10个测试场景只能给出初步成功率，不能据此宣称广泛泛化。

归档迁移（2026-12-08）：独立实验仓库的代码及完整历史已纳入原项目的 `archive/behavior-z-bc90-20261208` 分支，当前工作分支为 `teacher-student-distillation`。正式产物已移动至以上原项目路径；历史HDF5/checkpoint/日志内原始绝对路径未重写。详细非Git文件清单、旧新路径与恢复说明见 `BC90_Archive_Files.md`。
