# BC90 路线代码与非Git产物归档

归档分支：archive/behavior-z-bc90-20261208。
代码原tip：e1941d3ca335fb166184814fc3dcd8d5b1152916；该提交及此前完整历史已导入原项目 /home/nuaa/zbz/I-BFM-Code。
本次仅补充迁移文档、更新报告路径，不改变模型、训练或评估结果。没有推送GitHub。

原项目当前分支保留为 teacher-student-distillation（9830efd4d26f72161b8b4323f6f0a7bf276fee2a）。main及原工作区、暂存区不变；原未跟踪 replay_object_state.py 与 test.py 不纳入本归档，不改动。

## 未随普通代码Git提交的文件

| 文件 | 归档后位置 | 逻辑文件体积/说明 |
| --- | --- | --- |
| 正式训练权重、20轮选模trace、Student测试、Teacher验证/测试、日志、场景参数 | ibfm/runs/bc90_dynamic_20261208/ | 迁移前2174文件，4,205,873,089 B；best/latest/validation_candidate每份约200MB，全部保留 |
| 旧正确BC checkpoint及原训练记录 | ibfm/runs/archive/pre_bc90_20261208/oracle_transfer_v031/ | 11文件，401,257,634 B；未用于BC90初始化 |
| 旧Carry交互CSV/摘要 | ibfm/runs/archive/behavior-z-bc90-20261208/runtime_sidecars/carry_interactive/ | 6文件，2,317,451 B；原样保留 |
| 原90条HDF5及G1.4分析 | ibfm/data/object_state_v3/、object_state_g14/ | 原项目已有，实验仓库仅软链接，不复制、不删除 |
| 原Teacher真实权重和motion payload | checkpoints/ibfm-166m/、ibfm/cache/ | 原项目已有；实验仓库仅软链接或Git-LFS指针 |
| Python环境、__pycache__ | ibfm/.venv、运行缓存 | .venv为原项目环境链接；不提交环境或缓存 |

这些大二进制/运行产物并非不能用Git-LFS另行管理；本次没有将其塞进普通源码提交。runs/沿用原.gitignore，不会进入TeacherStudent分支的Changes/暂存内容。

## 本机结果与备份

本机原demo项目保留结果目录：D:/Program/demo/artifacts/IBFM-archive-20261208/。
其中完整保留原独立项目的非Git archive、artifacts、inputs和两份任务/审计文档，含原G1.4视频图片、39份本地HDF5备份、旧BC权重、历史bundle；另有repository-all-refs.bundle保存完整Git历史，local_migration_manifest.json记录移动位置。
最终报告可从 D:/Program/demo/reports/IBFM_BC90_Dynamic_Z_Report.md 查看，非Git清单可从同目录 IBFM_BC90_Archive_Files.md 查看。
较早的物体重建实验 artifacts/ibfm_g3_followup_20261207 不属于此路线，原地保留。

## 路径与可恢复性

旧独立A5000根目录 /home/nuaa/zbz/LLM-BFM-behavior-z-20261207 将被移除，不保留第二份仓库或兼容软链接。checkpoint、HDF5、原scenarios.json、日志内容不重写，保留科学记录和原SHA。
原scenarios.json SHA仍为 d7bc5cd1f4eef4ad8bf41a69e261051d91e120d46d54e765ca72b01afd92842f。
运行目录新增 archive_migration_manifest.json 记录旧新路径；scenarios.relocated.json 是仅替换路径的派生副本，供以后读取，不是已完成实验的原输入。
原launch脚本及checkpoint provenance含历史路径，不能把路径迁移误当作一次可直接原样续训；重新运行应在归档分支显式使用新的资源位置和新输出目录，保留原run不覆盖。Student best.pt自带模型结构和参数，可按新文件路径加载。

最终best.pt SHA256：dc60f5ed0c3e0300f939d048c297e6487e54ba3f62cab2868ba1404b6019f095。
所有数据移动均在服务器同一文件系统内rename，不经过本机或VPN传输大文件。
