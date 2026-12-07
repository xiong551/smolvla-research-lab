# 文献搜寻与阅读进展

2026-12-07。围绕模型与程序交接、参数输出、轨迹与反馈控制、视觉计算安排整理六篇论文。

## 开源代码核对

- **已核对论文对应实现**：STAGE、Realtime-VLA V2、VoxPoser、VLMPC、VLA-ADP。以下各项保留实际方法入口、固定提交和本次核对范围。
- **论文方法已读，代码证据继续补齐**：APPLV。已查论文、作者主页及公开仓库线索，当前按本项目第二类材料归档。

## STAGE：模型与程序怎样交接

[论文](https://arxiv.org/html/2611.35981v1)发表于2026年11月26日，已读方法第3节，并核对阶段协议、动作观察窗口与RTC接线代码。

其做法是保留当前目标及完成条件，在同一目标内协调VLA和程序执行；阶段推进时更新上下文。对应本项目，可把控制调用与执行反馈接入阶段管理，并在程序移动后根据新观测续接模型。

按本项目分类列为“别人已经做了的”。核对版本为`463cc908b4f5936dbd433da792244ff44b713c93`，实际入口包括[阶段协议](https://github.com/embodied-manipulation/stage-robotics/blob/463cc908b4f5936dbd433da792244ff44b713c93/stage/runtime/subgoal_core/protocol.py)、[观察节奏](https://github.com/embodied-manipulation/stage-robotics/blob/463cc908b4f5936dbd433da792244ff44b713c93/stage/runtime/subgoal_core/cadence.py)和[RTC上下文](https://github.com/embodied-manipulation/stage-robotics/blob/463cc908b4f5936dbd433da792244ff44b713c93/stage/stage_bridge/libero_rtc.py)。原评估使用其他VLA后端，SmolVLA接入可复用这些接口思想。

## APPLV：模型生成传统规划器参数

[论文v2](https://arxiv.org/html/2603.08862v2)修订于2026年7月14日，已读参数学习形式、模型结构和监督目标。

模型根据当前与历史观测回归速度限制、代价权重等参数，再交给经典规划器生成动作。它面向移动导航，使用Qwen2.5-VL及回归头；对本项目的启发是把监督扩展为“控制类型＋目标＋控制参数”，并记录各参数下的实际执行结果。

本轮检索范围为论文、作者主页及公开仓库线索；当前归入“别人没做的优化方向”中的论文阅读材料，方法代码证据继续补齐。

## VLA-ADP：运动窗口怎样影响视觉计算

[论文](https://arxiv.org/html/2509.22093)已回读第4.2节；[固定版本入口](https://github.com/chen7086/VLA-ADP/blob/d7094b09a4996847772c1fa975f09d863e1b759a/experiments/robot/libero/run_libero_eval_prune_v2.py)已核对窗口统计和连续剪枝控制。

论文按窗口运动量组织视觉预算；代码提供净位移与累计路程两种统计，并记录连续剪枝窗口。它属于“别人已经做了的”。本项目F08后续围绕运动统计、切换迟滞与连续窗口安排调优，视觉配置沿用已确认规格。

## Realtime-VLA V2：轨迹时间优化与反馈执行

[论文](https://arxiv.org/html/2603.26360)第3、4节介绍时序辨识、轨迹时间分配与跟踪。已核对[时间优化器](https://github.com/dexmal/realtime-vla-v2/blob/a36d02a7b241de1129af2048e749de58f95ead9c/server/optimizer.py)中的`TimeParameterizationMPC.solve_qp`和[执行器](https://github.com/dexmal/realtime-vla-v2/blob/a36d02a7b241de1129af2048e749de58f95ead9c/client/executor.py)中的跟踪与MPC入口。

其时间优化使用OSQP求解，再对轨迹重采样；执行端根据反馈跟踪。按本项目分类列为“别人已经做了的”，本次实现核对范围为轨迹处理与执行模块。对本项目的参考是衔接模型动作块、连续轨迹和已有LQR/MPC反馈。

## VoxPoser：从语言目标到空间代价与控制

[论文](https://arxiv.org/html/2307.05973)第3节把语言与视觉信息转成三维价值图，再供规划和闭环执行使用。已核对[路径规划](https://github.com/huangwl18/VoxPoser/blob/e3a4c9e57b6ecb45f91e19c80510091c8cbbcbce/src/planners.py)中的`PathPlanner.optimize`，以及[控制器](https://github.com/huangwl18/VoxPoser/blob/e3a4c9e57b6ecb45f91e19c80510091c8cbbcbce/src/controllers.py)的`execute`和`random_shooting_MPC`。

按本项目分类列为“别人已经做了的”。它属于语言模型、感知与传统规划的相邻框架，可帮助我们研究目标、避障要求和速度等信息怎样传给规划执行层。

## VLMPC：视觉语言信息参与候选动作选择

[论文](https://arxiv.org/html/2407.09829)第III节介绍条件动作采样、动作条件视频预测和代价评估。已核对固定提交`44898abdd01b6986fb9c29e2e4c5364ccf875bf2`的[规划与评分实现](https://github.com/PPjmchen/vlmpc/blob/44898abdd01b6986fb9c29e2e4c5364ccf875bf2/vlmpc.py)和[动作采样器](https://github.com/PPjmchen/vlmpc/blob/44898abdd01b6986fb9c29e2e4c5364ccf875bf2/sampler.py)。

公开Language-Table示例提供候选动作采样、预测、目标/障碍评分与动作选择路径，按本项目分类列为“别人已经做了的”。它可参考于让视觉语义目标参与控制器的候选动作评价。

## 接回当前工作

STAGE对应执行交接，APPLV对应参数输出，Realtime-VLA V2对应轨迹与反馈衔接，VoxPoser和VLMPC对应空间目标与代价设计，VLA-ADP对应视觉计算安排。现有仿真、控制与数据接口为这些方向提供接入基础。

[结构化来源记录](../evidence/literature_sources_20261207.json)保存章节、代码版本和摘要信息。
