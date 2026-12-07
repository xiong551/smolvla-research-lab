# 文献搜寻与阅读进展

2026-12-07。本轮围绕三个问题阅读：谁来执行、怎样按场景选控制参数、怎样按运动状态安排视觉计算。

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

## 接回当前工作

STAGE提供执行者交接参考，APPLV提供参数输出与监督参考，VLA-ADP提供计算时机参考。现有仿真、执行反馈和数据接口分别承接这三层研究；本轮结果为文献与实现阅读记录。
