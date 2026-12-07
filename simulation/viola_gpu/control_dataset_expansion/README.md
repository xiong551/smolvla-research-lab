# 布局与朝向示范扩充

扩展方块位置、朝向与机械臂起点，在两张4090上分别运行独立仿真进程。

已完成22个新增场景：训练16、验证3、测试3；传统控制教师成功11局，另外11局保留失败记录。加入历史来源后的数据共73条监督，训练45、验证17、测试11。

四个补充训练场景通过交换或固定机械臂起点，形成同位置同起点、对应两种物体朝向的示范。整任务成功提供正面动作监督，失败数据用于审计及适用的停止标签。

- `combined_preregistration.json`：场景清单。
- `variants.py`、`collect.py`、`schedule.py`：变化与并行采集。
- `combine.py`、`export_dataset.py`：合并与导出。
- `verify.py`：数据与轨迹核对。
- `prepare.py --describe`：查看流程。

[扩充数据](../../../data/expanded/)及[结果概述](../../../evidence/expanded_data.json)用于继续接入模型训练。
