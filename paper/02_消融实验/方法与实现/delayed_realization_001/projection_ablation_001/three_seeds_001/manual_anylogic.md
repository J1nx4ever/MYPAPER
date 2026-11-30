# 三种子模型接入和启动身份

本轮使用独立九车[模型副本](../../../../../../anylogic/3d/BG128-Full-NoWindow-S01-S03/BG128-Full-NoWindow-S01-S03.alp)，项目名为 `BG128-Full-NoWindow-S01-S03`，物理源模型为 [DRL-PPO-baseline1.alp](../../../../../../anylogic/3d/DRL-PPO-baseline1/DRL-PPO-baseline1.alp)。物料、路网、车队、服务和品位实现与九车模型保持逐字节一致。25 个外部资源已按历史 SHA 逐个核验，副本逆向还原后的字节与原件相同。[模型核验](../../../../../../reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/three_seeds_001/physical_model_verification.json)

| 副本对象位置 | 修改前 | 修改后及验收 |
| --- | --- | --- |
| 项目模型名 | DRL-PPO-baseline1 | BG128-Full-NoWindow-S01-S03，使编译项目与旧实验隔离。Java package 为 `fusion`。 |
| Additional classes → Baseline1CampaignPlan → 类正文 | 旧恢复 Java 计划，3,642 班 | 用[三组组合 Java 类](prepared_001/Baseline1CampaignPlan.java)替换。核对 index 0 / 1724 / 3448 分别返回 10100001 / 10102001 / 10104001。 |
| RL_Training → Properties → Number of runs | 3642 | 5172。每个种子各 1,024 训练班和 700 固定评测班，Freeform 开启、并行评估与 replications 关闭，每班停止于 28,800 秒。 |
| RL_Training → Presentation → Title | DRL : RL_Training | BG128 Full NoWindow S01-S03 - RL_Training，使操作者能识别正确的运行窗口。 |

### 首班与每阶段清单

下表给出每个新训练日程的首班身份。各表含余下 1,723 个 run、双种子、39 个阶段的 recording、配置 SHA 和绝对目录。路径列相对于项目 `experiments/lagrangian_ppo_v1/`。后两组的 recording 后缀 `s01_BG128` 是历史网络候选名，前缀与各组独立的 suite 标识训练日程。

| 日程与身份表 | 首班 run / 环境 seed / Actor 采样 seed | 首阶段 recording_id 与配置字节 SHA256 | 首阶段 Python 输出与 AnyLogic 物料事件目录 |
| --- | --- | --- | --- |
| [s01 逐班清单](../prepared_001/identities.csv) · [阶段配置](../prepared_001/launch_identity.json) | `10100001` / `226385300892350` / `245712351137944` | `bg128-full-no-window-projection-20261128-s01-s01_BG128_train_u0001`<br>`295ede5d0019e626f85229ecf0d79020a79364c1a1b1357a65d53acc45def492` | `runs/bg128-full-no-window-projection-20261128-s01/arms/s01_BG128/train_u0001`<br>`runs/bg128-full-no-window-projection-20261128-s01_materials/s01_BG128_train_u0001` |
| [s02 逐班清单](prepared_001/projection-s02/identities.csv) · [阶段配置](prepared_001/projection-s02/launch_identity.json) | `10102001` / `243748040315975` / `244018471632359` | `bg128-full-no-window-projection-20261128-s02-s01_BG128_train_u0001`<br>`1bfc524eb02b720184621ac8f66e970f101e520ba6187108b8554fc57a0d6e18` | `runs/bg128-full-no-window-projection-20261128-s02/arms/s01_BG128/train_u0001`<br>`runs/bg128-full-no-window-projection-20261128-s02_materials/s01_BG128_train_u0001` |
| [s03 逐班清单](prepared_001/projection-s03/identities.csv) · [阶段配置](prepared_001/projection-s03/launch_identity.json) | `10104001` / `184378426710758` / `91496332977374` | `bg128-full-no-window-projection-20261128-s03-s01_BG128_train_u0001`<br>`12448613dbcfb3f4750cfb99b3f094961571d000a0eede0012f7bad787168409` | `runs/bg128-full-no-window-projection-20261128-s03/arms/s01_BG128/train_u0001`<br>`runs/bg128-full-no-window-projection-20261128-s03_materials/s01_BG128_train_u0001` |

### 启动与验收

在新副本运行一次 `RL_Training`。Java 读取配置并启动该种子的 Python 控制器。每个种子使用独立 (u0)、优化器、预算 SQLite 和输出目录，等待前一组封存并释放 RPC 端口后进入下一组。`Main → On startup → awaitConfigSha256` 逐班校验身份与实际配置字节。在 `control/java_claims/` 核对唯一领取，在每班的 `material_receipt.json` 核对终局与四窗结算，每组最终以 1,724 条 COMPLETE 和 `suite_complete.json` 验收。查询指令见[运行说明](README.md)。
