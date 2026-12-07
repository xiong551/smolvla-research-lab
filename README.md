# SmolVLA Research Lab

研究 SmolVLA 的架构、推理效率，以及与传统控制算法的融合。

当前工作围绕**仿真环境、规划与控制执行、示范数据**展开，支持探索分层控制、融合控制及其他模型与控制器协同方式。

## 阅读入口

- [SmolVLA 架构与数据流](docs/architecture.md)：视觉语言部分、动作专家和动作生成过程。
- [轻量化方法与论文代码](docs/research-methods.md)：方法梳理、实现出处和固定版本。
- [论文阅读与开源代码详情](docs/literature-notes-20261207.md)：八篇论文的方法、固定代码版本，以及与现有仿真/控制/数据链路的对应关系。
- [F系列初测结果](docs/lightweight-results.md)：类别与成功率，重点为 F02、F08。
- [传统控制融合研究](docs/control-integration.md)：仿真、自动规划、LQR/MPC与反馈执行。
- [示范数据平台](docs/data-platform.md)：调用接口、监督标签与数据读取。
- [图像与结构化文件内容](docs/data-content.md)：相机画面、逐条标签与实验结果怎样对应。
- [代码使用](docs/reproduction.md)：环境、素材与阅读运行入口。

## 已有工作

`simulation/viola_gpu/` 提供GPU仿真、实测尺寸场景、传统控制与辨识、示范采集代码；`simulation/viola_sim/` 提供运动学、任务判定和策略适配等共享组件。`data/` 保存仿真图像与监督样本，`evidence/` 保存实验概述和来源信息。

以“抓起蓝色方块并放入三格框”为例：仿真提供观测与接触反馈，规划器生成阶段目标，控制器跟踪执行，数据平台记录执行前观测、控制指令和结果。

当前已完成传统控制教师及数据链路，教师目标来自仿真物体状态。下一阶段研究SmolVLA的控制选择、目标与参数输出，再评估模型和控制器的协同效果。

第三方来源与固定版本见[来源说明](THIRD_PARTY.md)。
