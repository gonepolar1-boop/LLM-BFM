# 4090 主项目资源清单

资源现已统一在主项目 /data/zhuobuzhen/I-BFM-Code。临时实验克隆已删除，旧实验代码导入主仓库archive/student-s4-ablation-20261211分支；当前活跃分支、HEAD和暂存区保持原样。本轮没有运行模型或训练。原data/README.md中的129,502帧是A5000历史统计。

## 数据来源与边界

**A5000 原始90条及新增180条未迁回。这里的90+180条是4090重新采集的270条任务轨迹重新分组，不是原文件恢复，也不是新采集了两遍。** 每任务前30条进入90条目录，后60条进入180条目录；不重编号、不修改HDF5，270条逐文件SHA256与原采集清单一致。全部成功与失败轨迹均保留。

| 目录/任务 | Episode | 控制帧 |
| --- | ---: | ---: |
| `data/ibfm_teacher_90_episodes/push_box` | 30 | 27,959 |
| `data/ibfm_teacher_90_episodes/carry_box` | 30 | 30,449 |
| `data/ibfm_teacher_90_episodes/kick_box` | 30 | 68,750 |
| `data/ibfm_teacher_180_episodes/push_box` | 60 | 68,720 |
| `data/ibfm_teacher_180_episodes/carry_box` | 60 | 55,964 |
| `data/ibfm_teacher_180_episodes/kick_box` | 60 | 132,417 |

合计270条任务轨迹、384,259帧，Push/Carry/Kick各90条。Carry附带对应scene XML、YAML、motion及scene.json；复制的场景文本中的实验项目绝对路径已改为主项目，HDF5采集时的历史路径保持原样以保留来源。

- `ibfm_teacher_behavior_90_episodes/`：额外90条真实行为轨迹、135,000帧；locomotion/recovery/switching各30条，实际HDF5保留在push_box子目录。Recovery包含显式姿态干预，保持采集时的discontinuity标签，不视作自然外力恢复。
- `ibfm_teacher_counterfactual_270_k4/`：270条任务轨迹对应的K=4反事实动作标签，不是新增物理轨迹。
- `ibfm_teacher_counterfactual_360_k4/`：270任务+90行为轨迹对应的K=4反事实标签。两个CF目录的manifest保留原来源路径和哈希；它们没有被重写成新采集数据，使用时应显式传入当前的90、180及行为90目录。
- `ibfm_goal_reference_3_episodes/`：3条Goal Inference参考轨迹，仅用于评价，不混入训练。
- `ibfm_replay_buffer1/checkpoint/buffers/train_rank_0/buffer.hdf5`：原已下载的官方Replay Buffer1，28,211,214,336字节；buffer1是保存编号，不是官方rank1。旧 `runs/ibfm_166560m_replay` 保留为相对符号链接，不重复存储28GB。

上面360条真实训练轨迹合计519,259帧。90与180目录互不重叠；行为90不是历史任务90。

## 权重与归档

- 原I-BFM166M Teacher、BFM-Zero和官方部署资源保持原位置，未修改。
- 七组失败实验的12份100/200轮Student副本已按原清单SHA核对后清理（约5.015GiB）；不再保留runs/student_distillation_checkpoints_v1目录。
- 旧代码和source_version_v*.json/tar.gz源码快照仅保存在主仓库archive/student-s4-ablation-20261211分支，实体runs副本已清理。
- 报告的Git路径为ibfm/docs/archive/Student_Distillation_Ablation_20261211.md；指标、配置和迁移清单在同一归档分支的ibfm/runs/student_ablation_v1树中，不代表当前活跃工作区存在该目录。

## 迁移与保护

临时项目 /data/zhuobuzhen/I-BFM-Code-student-ablation 已在核对后删除。360条训练轨迹和3条Goal参考HDF5逐文件SHA一致；CF270/360所有文件与CF360分片覆盖也已实际核对。未新增物理轨迹或修改训练HDF5。原始/CF manifest中的旧来源绝对路径是历史记录，实际使用主目录规范名称。

90份Carry场景robot_config.yaml原先仍指向不存在的旧tasks270目录，现仅修正xml_path到同目录真实XML；HDF5与场景数值参数不变。原始场景文本、270集采集清单、分片manifest仅保存在归档分支的ibfm/runs/student_ablation_v1/provenance，修改前后哈希见同分支workspace_migration清单。

主项目当前代码与旧归档版本分开：experiment/student-distillation-ablation现有HEAD和暂存区保留；查看旧七组代码使用归档分支，未覆盖当前Student实现。共享环境仅补充.venv链接，没有安装或修改依赖。

训练目录可传入data/ibfm_teacher_90_episodes和data/ibfm_teacher_180_episodes；需要行为数据时另加data/ibfm_teacher_behavior_90_episodes。90+180是原270条的分组，不能重复计数。CF使用规范270_k4或360_k4目录，不再叠加旧shards。

## 运行产物清理（2026年12月11日）

363份采集侧旁路CSV已按用户要求删除（约464MiB），随后删除整个ibfm/runs/student_ablation_v1运行副本。原始HDF5、反事实标签及其data目录中的场景/调度文件未修改。报告、最终指标、聚合case、源码快照和来源记录仍在主仓库archive/student-s4-ablation-20261211分支，不需保留重复工作目录；本文件及JSON中的旧runs绝对路径为历史来源。

行为90条全部复用Push场景与launcher，因此task及目录名均为push_box；按behavior_family区分locomotion/recovery/switching各30条，不是三个任务各30条。每条1500步、总135,000帧。Recovery包含计划注入的倒地姿态。
