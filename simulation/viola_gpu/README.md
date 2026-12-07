# Viola GPU仿真与传统控制

本目录保存已运行研究的代码。总体链路见[控制融合研究](../../docs/control-integration.md)，环境与入口见[代码使用](../../docs/reproduction.md)。

- `gpu_sim.py`：GPU物理推进与相机观测。
- `measured_scene/`：实测尺寸与机位场景。
- `classical_control/`、`smooth_control/`：反馈执行与轨迹平滑。
- `identification_full/`、`control_integrated/`：执行链辨识与控制比较。
- `staged_control/`：自动规划及抓取、搬运、放下三阶段执行。
- `control_dataset/`、`control_dataset_expansion/`：调用接口和示范数据。

当前已有控制教师与数据链路，后续接入模型的操作选择和目标输出。
