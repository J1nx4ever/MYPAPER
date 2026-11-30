# Full s01 的显式分窗投影闭环消融

本实验检验，在已经提供业务图、FIFO 和物料承诺的条件下，向策略显式提供本窗和次窗的加工预测是否改善实际破碎品位。对照臂采用已经完成训练和固定评测的 Full s01/u32。新增一臂从独立初始化开始，在相同的 s01 混合工况日程上采集自己的派车、排队、卸载与破碎轨迹。[原机制预案](../README.md) · [逐阶段启动清单](prepared_001/launch_identity.json) · [AnyLogic 接入步骤](manual_anylogic.md)

## 唯一的观测改动

原始 1,519 维物理观测照常进入两层业务图。两臂都先按同一契约计算并校验完整 C128。新臂在 Actor 和 Critic 实际读取摘要时，对零基半开区间 `[46:66]`、`[68:88]` 各置零 20 项，采集、PPO 更新与固定评测使用同一规则。Actor 的公共摘要仍为 88 维，另有四个各 10 维的候选块。Critic 的摘要输入宽度仍为 128。Actor 有 260,481 个可训练参数，Critic 有 185,297 个，与 Full 一致。[实现与40个字段的定义](../../../../../business_graph_projection_ablation_v1/models.py) · [模型与学习器回归](../../../../../business_graph_projection_ablation_v1/test_projection.py)

| 保留的 88 项 C128 输入 | 屏蔽的 40 项 C128 输入 |
| --- | --- |
| 全局时钟、当窗实际破碎吨位与金属、物料池、各窗时长与名义产能、四个候选的合法性、品位和 ETA 等 | 本窗与次窗中按 FIFO 或名义到达时刻分配的量与金属，以及相应的品位、边界、预测剩余可调产能和不确定性等 |

卸点图节点仍有 16 个有序 FIFO 槽。该比较衡量显式计算窗预测带来的附加效果，策略仍能从有序队列自行学习时序。 用封存的 186 个实际派车观测独立校验时，去投影模型和对同初始化 Full 手动屏蔽这 40 项所得的 Actor、Critic 输出均逐项相等。[真实状态回放核验](../../../../../reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/archived_state_mask_verification.json)

## 训练及评测

| 阶段 | 班次 | 配对依据 |
| --- | ---: | --- |
| 从 u0 训练至 u32 | 32 批 × 32 班 = 1,024 | 与 Full s01 逐班相同的工况和 RPC 预期值，新初始化、新环境与 Actor 采样种子，相同的 PPO 及成本配置 |
| 固定 u32 闭环推理 | 7 个工况 × 100 班 = 700 | 与原 Full s01/u32 逐槽复用工况、环境 seed 和 Actor 采样 seed。评测优化器更新数为零 |

五个共同留出工况为 `held_order_1`、`held_order_2`、`new_numeric`、`joint_shift` 和 `waste_swap`。主集共 500 对班次；`nominal` 与 `grade_swap` 各 100 对，分别报告。同一组 100 对种子跨工况复用。新组 1,724 个物理运行各有独立 run 身份，32 个训练阶段与 7 个评测阶段各用独立 recording 和配置。全部逐班身份见[运行与双种子表](prepared_001/identities.csv)。

## 结局与判读

以 `PROCESS` 的实际吨数和金属量核对四个 `WINDOW_CLOSE`。主指标为以 27% 为中心的非空窗等权品位 RMSE（品位百分点）及 26%–28% 之外的非空窗比例，另报空窗数与含空窗失败率。每个班同时报告整班达标、矿废达产、四窗合规与等待时间。物料机制量包括跨窗破碎吨位、高于目标品位的跨窗吨位、跨窗吨位占比及班末仓内余量。[统计与回执核验代码](projection_report.py)

架构差统一取“去投影 − Full”。固定这一对 s01 权重，按 100 个双种子槽抽取 5,000 组配对自助样本，在每次抽样中两策略和各工况共用同一组槽，给出差值的 95% 区间。训练随机性和跨训练日程的波动需要独立复现才能估计。

**已封存的对照臂。** 七工况的 700 份 Full 班次均已从物料日志核对。五留出工况中整班达标 498/500，2,000 个实际窗全部非空且在带内，品位 RMSE 为 0.3167 个百分点，平均跨窗破碎 804.74 吨/班。标称的 400 窗中有 2 窗越界，`grade_swap` 的 400 窗中有 1 窗越界。新臂的分窗投影效应由实跑结束后的 `projection-s01/paired_evaluation.json` 给出。[历史 Full 对照核验](../../../../../reports/token_attention_001/business_graph_summary_009/delayed_realization_001/projection_ablation_001/archived_full_control.json)

准备和离线检查不登记物理班。完整预算接续 REINFORCE 配对评测的恢复账本，保留转移额度和历史禁重。准备时有效分配为 54,030 班，毛登记为 54,687 行。实际启动按届时合并账本增加 1,724 班。[预算入口](projection_budget.py)

## 三个训练日程

本轮计划现已扩展到 s01、s02、s03，各自独立重训并配对到对应 Full。s01 继续使用上述原包，三个日程在同一模型副本中按序启动。[三日程运行与评测](three_seeds_001/README.md)
