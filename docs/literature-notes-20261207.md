# 文献搜寻与阅读进展

2026-12-07。围绕模型与程序交接、参数输出、轨迹与反馈控制、视觉计算安排整理八篇论文。本页保留方法说明、代码入口及与当前工作的对应关系。

## 开源代码核对

- **已核对论文对应实现**：STAGE、Realtime-VLA V2、VoxPoser、VLMPC、VLA-ADP、Code as Policies，以及SayCan的桌面仿真版本。以下各项保留实际方法入口、固定提交和本次核对范围。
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

## Code as Policies：让语言目标接到可执行接口

[论文v4](https://arxiv.org/html/2209.07753v4)的方法第III节将语言转为调用感知、几何和控制接口的程序，并递归补全所需函数。已阅读官方[交互示例](https://github.com/google-research/google-research/blob/71896d4b6816983672aa6999e2dc92a3cfe904e4/code_as_policies/Interactive_Demo.ipynb)中的`LMP.__call__`、`LMPFGen.create_new_fs_from_code`与`LMP_wrapper`，以及[反馈控制示例](https://github.com/google-research/google-research/blob/71896d4b6816983672aa6999e2dc92a3cfe904e4/code_as_policies/Experiment_%20Reactive%20Controllers%20on%20Toy%20Tasks.ipynb)中的`follow_wps`。

交互代码把对象名或平面位置交给抓放接口；反馈示例读取位置、速度和雅可比，调用生成的控制函数计算力矩。按本项目分类列为“别人已经做了的”，核对范围为这些公开示例。对Viola，可将语言理解接到已有的控制标记、目标与参数接口，并由当前位置指令执行链完成运动。

## SayCan：同时考虑任务目标与技能可执行性

[论文v2](https://arxiv.org/html/2204.01691v2)第3节结合语言给出的技能相关性与技能可行性，第6节介绍公开桌面环境。已阅读官方[桌面实现](https://github.com/google-research/google-research/blob/a0080d35561b0a02504bf303edc4ba7f8011b5f8/saycan/SayCan-Robot-Pick-Place.ipynb)的`gpt3_scoring`、`affordance_scoring`、候选分数相乘与`run_cliport`执行入口。

桌面示例根据检测到的对象生成候选可行性，再与语言分数结合选择抓放操作；论文机器人系统使用技能价值函数。按本项目分类列为“别人已经做了的”，代码核对对象是桌面版本。对Viola，可用现有可达性、碰撞筛选和执行反馈组织候选技能及其可行条件。

## 怎样接到现有仿真、控制与数据链路

| 当前问题 | 阅读对应 | 可落到的接口与数据 |
| --- | --- | --- |
| 模型和程序何时交接 | STAGE | 阶段目标、完成条件、执行反馈，以及交接后的新观测 |
| 怎样选择传统算法参数 | APPLV | 观测与参数档位对应；保存每档的执行结果，为场景选参提供监督 |
| 语言怎样表达调用与目标 | Code as Policies | 控制标记、目标位置/朝向、参数及调用返回值 |
| 怎样选择当前可执行的技能 | SayCan | 目标相关性、可达性/碰撞结果、抓持状态与候选调用 |
| 模型动作怎样连续执行 | Realtime-VLA V2 | 动作块、连续参考、时间分配与反馈跟踪 |
| 视觉语义怎样进入规划 | VoxPoser、VLMPC | 空间目标、候选轨迹与代价评估 |
| 怎样按运动阶段分配计算 | VLA-ADP | 运动窗口、视觉预算与阶段切换记录 |

### 将“控制标记＋目标”扩展到参数选择

现有[控制调用接口](../simulation/viola_gpu/control_dataset/contract.py)与[三阶段控制](../simulation/viola_gpu/staged_control/)提供执行基础。模型的输出可以逐步扩展为控制类型、目标和可调整参数；执行端将它们转成具体轨迹与控制指令，再返回完成情况和观测。这样可以分别研究阶段分工、目标选择和参数选择。

参数监督可由同一训练场景下的不同参数执行记录形成：先比较完整任务成败，再按已确定的时间或运动质量目标组织标签。为研究“根据场景选择”，需要记录不同场景下不同档位各自更适合的例子，并与固定档位执行比较。训练、验证、测试的布局与数据来源分别保留。

### 把一次交接保存成完整的数据

每次调用对应执行前图像、关节状态、任务文字、前次结果，以及本次控制类型、目标与参数；调用结束再保存实际到位、抓持和放置结果。这能将STAGE的交接问题、APPLV的参数输出问题，以及SayCan的可执行性判断接到同一条数据链上。目标与参考轨迹由当前规划器提供时，也在记录中保留相应来源。

## 接回当前工作

STAGE对应执行交接，APPLV对应参数输出，Code as Policies对应程序接口表达，SayCan对应技能相关性与可行性，Realtime-VLA V2对应轨迹与反馈衔接，VoxPoser和VLMPC对应空间目标与代价设计，VLA-ADP对应视觉计算安排。现有仿真、控制与数据接口为这些方向提供接入基础。

[结构化来源记录](../evidence/literature_sources_20261207.json)保存章节、代码版本和摘要信息。
