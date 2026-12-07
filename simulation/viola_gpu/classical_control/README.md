# 位置伺服反馈控制

实现“模型关节目标→LQR/MPC反馈修正→位置伺服执行”的仿真链路。

- `identify.py`：六关节局部伺服响应辨识。
- `controllers.py`：LQR与线性MPC。
- `evaluate.py`：预登记、组合复用与闭环记录。
- `check_controllers.py`：与独立数值解核对。

本阶段在初始姿态附近采集360条训练和160条独立激励样本，六关节留出单步位置RMSE为0.000132～0.003953rad。后续[完整执行链辨识](../identification_full/)扩展姿态、夹持、平滑器与延迟；总体进展见[融合研究](../../../docs/control-integration.md)。
