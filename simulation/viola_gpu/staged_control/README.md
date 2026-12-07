# 自动规划与三阶段LQR

根据仿真物体状态建立抓取、搬运/调姿、放下的参考路径，结合实际关节、夹持与放置反馈切换阶段。

已有自动抓取候选、运动学与碰撞筛选、抓稳试抬、带载路径、连续中间点、轨迹限幅和反馈修正。三组毫米级位置扰动留出场景均完成任务。

- `planner.py`、`online_plan.py`、`cartesian.py`：规划与路径生成。
- `physics.py`、`executor.py`：局部线性化和反馈执行。
- `run.py`、`rollout.py`：任务入口、配置与已完成组合复用。
- `parameters.json`：阶段参数。

[结构化结果](../../../evidence/three_stage_control.json)保存完成情况，后续[调用平台](../control_dataset/)把这些阶段封装成统一接口。
