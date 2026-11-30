# 用九车模型启动 Full s01 分窗投影消融

以项目的 [DRL-PPO-baseline1.alp](../../../../../anylogic/3d/DRL-PPO-baseline1/DRL-PPO-baseline1.alp) 另存独立副本，保留 `fusion` 包名以及同目录的 JAR、图片和 `3d/` 资源。新副本可命名为 `BG128-Full-NoWindowProjection-S01`。本轮运行实验为参数变化实验 `RL_Training`。

| 在副本中的位置 | 现有内容 | 本轮内容、作用及核对方式 |
| --- | --- | --- |
| 模型树 → Additional classes → `Baseline1CampaignPlan` → Java 类正文 | 九车模板保存的是历史恢复计划，`jobCount() == 3642`、`resumeOffset() == 3254` | 将整个类正文替换为[本轮 Java 类](prepared_001/Baseline1CampaignPlan.java)，package 由编辑器管理。新计划从 index 0 读取独立身份。核对 `jobCount() == 1724`、`resumeOffset() == 0`、`runIndex(0) == 10100001`、`runIndex(1723) == 10101724`。 |
| 模型树 → `RL_Training` → Properties → Number of runs | 3642 | 改为 **1724**。前 1024 班产生 32 次 PPO 更新，后 700 班固定检查点。Freeform 开启，Allow parallel evaluations 和 Use replications 均关闭，停止时刻为 28,800 秒。 |

**核对握手和工况。** `RL_Training → Parameters → Freeform` 中的 `experimentRunIndex`、`experimentSeed`、`boundaryRecordingId`、`boundaryEventRoot`、`materialEventRoot` 通过新 helper 的 `runIndex`、`environmentSeed`、`recordingId`、`eventRoot`、`materialRoot` 逐班给值。`Main → Agent actions → On startup` 以 `Baseline1CampaignPlan.awaitConfigSha256(...)` 核验配置。`Main → init1` 通过 `loadIsOre`、`loadGrade`、`loadGradeHalfRange` 初始化四个装载点，道路限速取 `roadSpeedLimit`。端点为 `127.0.0.1:50051`，矿废目标为 16,000 吨和 4,000 吨。Java 使用 `dispatchPolicy=3`，启用物料日志，关闭边界逐请求记录和离线采集。首班全部身份和路径见[冻结清单](prepared_001/launch_identity.json)，其余各班见[逐班身份表](prepared_001/identities.csv)。

**首班身份。** 以下两条路径相对于 `experiments/lagrangian_ppo_v1/`。每批会换用下一阶段的配置文件、recording 和目录。

| 项目 | 首班冻结值 |
| --- | --- |
| run / 环境 seed / Actor 采样 seed | `10100001` / `226385300892350` / `245712351137944` |
| recording_id | `bg128-full-no-window-projection-20261128-s01-s01_BG128_train_u0001` |
| 首阶段配置字节 SHA256 | `295ede5d0019e626f85229ecf0d79020a79364c1a1b1357a65d53acc45def492` |
| Python 输出目录 | `runs/bg128-full-no-window-projection-20261128-s01/arms/s01_BG128/train_u0001/` |
| AnyLogic 物料事件目录 | `runs/bg128-full-no-window-projection-20261128-s01_materials/s01_BG128_train_u0001/` |

**先预检，再启动。** 以下命令从项目根目录执行。预检成功后，在新副本内保存、构建，然后运行一次 `RL_Training`。Java 在首个物理 run 的握手中启动 Python 控制器。

```bash
cd /home/jinx/Faith
PLAN=experiments/lagrangian_ppo_v1/change_plans/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001
/home/jinx/miniconda3/envs/anylogic-env/bin/python -B "$PLAN/projection_run.py" --check
/home/jinx/miniconda3/envs/anylogic-env/bin/python -B "$PLAN/projection_run.py" --suite "$PLAN/prepared_001/suite.json" --status
```

核对首班 Java 领取凭证 `control/java_claims/run_10100001.once.claim`，同时核对第一批的 32 个物料回执和 u1。若控制器写出 `STOP.properties`，保留现场与已领取的身份，依据 `--status` 和 `launch/controller.log` 判定中断位置。正常结束时，Python 输出根的 `suite_complete.json` 应有 1,024 个训练班、32 次更新、700 个独评班及零次评测优化器更新。五留出工况、标称与 `grade_swap` 的实际窗结算与配对区间在 `reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/projection-s01/paired_evaluation.json` 的 `metric_scopes` 中。
