# Full 显式分窗投影消融的三个训练日程

首轮包括 s01、s02 和 s03。每组新增一套去投影策略，从独立、可复现的 u0 出发，按对应 Full 的 1,024 个混合训练工况进行 32 次 PPO 更新，随后固定 u32 闭环评测 700 班。s01 沿用已冻结的身份包。所有策略保留两轮图传播、16 槽有序 FIFO、候选 ETA 及其余 88 项承诺特征。Actor 和 Critic 在 C128 校验通过后各自屏蔽 `[46:66]` 和 `[68:88]`，从采集、更新到评测执行同一规则。[干预定义与回归测试](../README.md)

| 训练日程 | 新物理 run，训练后接评测 | Full 五留出整班达标 | Full 窗品位 RMSE（百分点） | Full 越界窗 | Full 跨窗破碎（吨/班） | Full 班末仓余（吨/班） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| s01 | 10100001–10101724 | 498/500 | 0.3167 | 0/2000 | 804.74 | 302.04 |
| s02 | 10102001–10103724 | 496/500 | 0.2995 | 3/2000 | 776.94 | 320.09 |
| s03 | 10104001–10105724 | 488/500 | 0.3270 | 10/2000 | 730.91 | 317.69 |

以上是历史 Full 对照结果。2,100 个历史独评班的 checkpoint、回执、物料日志和实际窗结算已核验；训练与评测数据分别保存在各自新活动目录。[历史对照证据](../../../../../../reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/three_seeds_001/archived_full_controls.json)

## 对比环境与结局

- 同日程两臂逐班核对工况与 RPC 预期配置，PPO 设置、网络宽度、合法动作规则及成本函数相同。新臂的初始化、训练环境和训练 Actor 种子独立，各自采集 on-policy 轨迹。
- 每个冻结 u32 在七个工况各跑 100 个完整班，逐槽核对对应 Full 的工况、环境 seed 和 Actor 采样 seed。两臂的物理 run、recording、配置文件、模型状态和目录独立。共用的 100 个评测双种子槽贯穿各工况和日程。
- 五个共同留出工况为主集，标称与品位对换单列。主指标为实际破碎品位相对 27% 的非空窗等权 RMSE（品位百分点），以及非空窗中落在 26%–28% 之外的比例。列出越界数、非空窗分母、空窗数与含空窗失败率。整班达标作为任务结局。同表列出两项物理机制量，分别为按批次累计在卸载窗之后实际破碎的吨数，以及班末已卸但尚未破碎的吨数，均以吨/班表示。判断时结合品位与产量解释物料去向。

## 配对差值的两种不确定性

每项差值取“去投影 − Full”。同一日程固定一对 u32 权重，在 100 个环境与 Actor 双种子槽上有放回抽取 100 槽，重复 5,000 次。每次抽样在两臂、各工况间使用相同的槽序列，保留所选班的全部实际窗并重新计算 RMSE 或比例。逐日程给出效应点估计、95% 配对 Bootstrap 百分位区间，以及估计值在重采样中的方差和标准误。若面板中从未出现越界，重采样也无法生成未观测到的事件，此时应连同越界数和分母解读。

固定评测面板，对三个日程的配对差等权求均值，同时列出三个差值的方向、样本方差、标准差和均值的近似配对 t 区间（自由度 2）。这个方差描述三对已训练策略之间的差异，含独立初始化和训练轨迹带来的波动。另给固定六个权重时的均值区间，三个日程共同重采同一批评测槽。这两种不确定性分别呈现。[冻结统计实现](three_report.py)

封存后，[成稿脚本](reporting_001/render_results.py)将三个逐日程区间带入同一张表，并复算两层方差。它校验各日程回执和比较文件的 SHA256，在同主题报告目录下写入 `reporting_001/results.md` 与 `results.json`。本机当前用户会话中的 `bg128-projection-three-paper-20261128.path` 在最终汇总文件发布后触发成稿。再次核对成稿时，用项目 Python 运行该脚本的 `--check`。

三组同向时使用“在所测三个日程中方向一致”的表述，并结合效应大小和区间判断实际意义。当方向混杂、差异很小或区间仍兼容实质相反的结论时，复核完成后由用户决定是否补 s04、s05。

## 归一化与屏蔽位置

C128 的吨位、时间、品位偏差等字段按预定义物理尺度编码。完整摘要通过校验后，去投影臂将当前窗和次窗各 20 项置零。Actor 公共摘要经过 `Linear(88, 32) → ReLU`，其中 48 项保留原值；每个候选的 10 项特征单独经过 `Linear(10, 16) → ReLU`。Critic 的摘要经过 `Linear(128, 32) → ReLU`，88 项保留原值。两个摘要读出和后续融合均无跨摘要维度的 LayerNorm 或 BatchNorm。图支路的 `LayerNorm(64)` 作用于 64 维节点表示，位于摘要融合之前。按冻结 s01 配置重建后，Actor 和 Critic 各有六个节点 LayerNorm，离线探针验证了保留列逐值一致。[冻结配置的归一化核验](../../../../../../reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/three_seeds_001/reporting_001/normalization_check.json) · [Actor 与 Critic 读出](../../../../../../business_graph_summary_v1/models.py) · [摘要屏蔽实现](../../../../../../business_graph_projection_ablation_v1/models.py) · [图节点编码](../../../../../../business_graph_summary_v1/encoder.py) · [图消息传递](../../../../../../business_graph_summary_v1/graph_layers.py)

因此，40 个常数零不会通过共享均值或方差重标定保留字段。它们在线性层加权和中的贡献消失，后续激活可以改变。已有 186 个真实派车观测的回放验证，在相同初始化和观测下，去投影模型的 Actor、Critic 均与对 Full 手动屏蔽这 40 项得到的输出逐项相等。[真实观测回放验证](../../../../../../reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/archived_state_mask_verification.json)

## 运行与验收

一次运行独立模型的 `RL_Training`，依次执行 s01、s02、s03。每个种子在自己的握手完成后登记 1,724 班。三组共 3,072 个训练班、2,100 个评测班，96 次训练更新。后续种子待这三组的结果出来后再决定。[完整启动清单](prepared_001/launch_identity.json) · [模型接入与首班验收](manual_anylogic.md) · [预算入口](three_budget.py)

三个阶段的状态可从下列命令读取。运行结束后三份 `suite_complete.json` 应各记载 32 次训练更新、1,024 个训练班、700 个评测班和零次评测更新。三个日程的汇总写入同主题 `reports/` 下的 `paired_evaluation_summary.json`。

```bash
cd /home/jinx/Faith
PLAN=experiments/lagrangian_ppo_v1/change_plans/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/three_seeds_001
PY=/home/jinx/miniconda3/envs/anylogic-env/bin/python
"$PY" -B "$PLAN/three_run.py" --suite "$PLAN/../prepared_001/suite.json" --status
"$PY" -B "$PLAN/three_run.py" --suite "$PLAN/prepared_001/projection-s02/suite.json" --status
"$PY" -B "$PLAN/three_run.py" --suite "$PLAN/prepared_001/projection-s03/suite.json" --status
```

**启动验收。** 三日程串行实验已于 2026-11-28 在独立 AnyLogic 模型中启动，首先运行 s01。首个 s01 物理班 10100001 已封存，记录 188 次派车决策、4 个实际结算窗。与历史 Full s01 对应训练槽相比，全部 214 个冻结 RPC 配置字段逐项一致；初始化记录已核对新 u0 和空优化器。s02、s03 随前序组完成后各自启动。[现场验收](../../../../../../reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/three_seeds_001/launch_confirmed.json)
