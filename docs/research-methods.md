# 轻量化方法及论文/代码核对

分类沿用项目既定口径：“别人已经做了的”收录已核对对应方法代码实际公开的论文；“别人没做的优化方向”收录待验证迁移、本项目方案，以及代码证据待补的论文和工程线索。两类用于组织当前研究与后续验证。以下整理2026年10—11月的核对记录，并于2026年12月7日复查四篇论文的元数据与对应代码入口。

## 别人已经做了的

- **PyTorch/ONNX 部署研究**：[论文](https://arxiv.org/abs/2609.14146v2)、[固定代码](https://github.com/rafiqul713/smolvla-libero-onnx/tree/11f9afad003d3888320df5cea811be5ca6041ae2)、[导出方法](https://github.com/rafiqul713/smolvla-libero-onnx/blob/11f9afad003d3888320df5cea811be5ca6041ae2/scripts/export_smolvla_lang_width.py)。直接使用 SmolVLA，说明部署时需要同时检查图结构、语言输入宽度、延迟和闭环成功率；导出图中的数据类型和算子提供实际执行精度的依据。
- **vla.cpp**：[论文](https://arxiv.org/abs/2606.08094v2)、[SmolVLA 方法实现](https://github.com/VinRobotics/vla.cpp/blob/06ffae9a143eef42eb5e27c2372998225e7d06cb/src/models/smolvla.cpp)。以 C++ 运行时与后端封装组织模型推理。各模型的算子与测量结果按对应实现分别记录。
- **FoldQuantVLA**：[论文](https://arxiv.org/abs/2609.24433v1)、[量化方法代码](https://github.com/cair-vinuni/FoldQuantVLA/blob/7d98edd705c33ef994b3caf8c2c93d28da78413a/foldquant/foldq.py)。把校准、表示变换、权重处理和原生低比特执行一起设计。原评估模型包含 GR00T 与 π0.5；迁移 SmolVLA 需要另行实现和验证。
- **FastVLA**：[论文](https://arxiv.org/abs/2610.22146)、[方法实现](https://github.com/jiuyixu25/FastVLA/blob/31644f9c8fd2b51e8dfde89f8baf04fe8dc44e6d/fastvla/core.py)。根据任务与视觉 token 的关系评分，再随时刻调整视觉预算。原评估包含 OpenVLA、OpenVLA-OFT、CogACT，其论文结果用于理解方法，SmolVLA迁移效果由本项目实验评估。
- **缓存与运动状态相关模块**：[VLA-Cache 实现](https://github.com/siyuhsu/vla-cache/blob/a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/experiments/robot/vla_cache_utils.py)对应[论文](https://arxiv.org/abs/2502.02175)；[VLA-ADP 运动窗口实现](https://github.com/chen7086/VLA-ADP/blob/d7094b09a4996847772c1fa975f09d863e1b759a/experiments/robot/libero/run_libero_eval_prune_v2.py)对应[论文](https://arxiv.org/abs/2509.22093)。已核对范围分别为静态 patch/任务相关保护与窗口统计/剪枝开关；原基座与迁入 SmolVLA 的修改分开判断。

## 别人没做的优化方向

- 本项目将部分视觉选择、运动保护和动作生成配置组合到 SmolVLA 中，公开结果只概述到 [F0x 类别](lightweight-results.md)。研究价值结合实现效果、模块配合与文献对应关系分析。
- 量化、少步生成、额外特征复用、专家结构调整等方向，需要先定位实际瓶颈，再核对兼容性与任务效果；这些方向按瓶颈分析、实现和效果验证依次推进。
- [Jetson 工程先例](https://github.com/eetmie/jetson-orin-nano-vla/tree/341eddb7d46a978357f205cab22201e846557199)已有公开实现，当前材料以工程代码形式归档，按本项目口径放在本类。设备、测量口径和代码版本随来源保留，供后续目标硬件评估参考。

## 怎样判断改进

参数/计算减少、数值精度调整、运行时效率、并行和异步调度分别说明。保留模型版本、输入设置和对照条件；分别报告模型动作块延迟、完整回合耗时与任务成功情况。后续实验通过分阶段计时和一致条件对照分析收益来源。
