# LQR与连续轨迹平滑

在模型关节目标与位置伺服之间增加Ruckig连续轨迹，按速度、加速度和jerk限制生成每毫秒的位置命令。

- `execution.py`：连续轨迹与物理推进。
- `diagnose.py`：保存动作流的执行诊断。
- `evaluate.py`：配置登记与模型闭环。
- `summarize.py`：运动指标汇总。

温和平滑配置的一局开发实验完成抓放，较强平滑配置的一局记录为失败。成功局的67ms位置差分加速度RMS下降58.36%、jerk RMS下降69.25%，仿真完成时间增加18.39%。这些记录用于观察运动平缓程度与响应时间的关系。

轨迹方法来源为[Ruckig](https://github.com/pantor/ruckig)，项目使用其本地state-to-state接口。总体进展见[融合研究](../../../docs/control-integration.md)。
