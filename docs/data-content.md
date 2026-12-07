# 图像、标签与结构化结果

## 图像里有什么

图像来自三格抓放任务的仿真相机，内容包括机械臂与夹爪、蓝色方块、三格框和桌面。每张为640×480的RGB画面，对应下控制指令前的状态。

例如[这张抓取前画面](../data/expanded/images/b498d6ad4821b9cac9d39c88.png)，与同名sample_id的监督记录相连。历史图像按保存状态回放生成，供模型读取执行前观测。

## 每条标签记录什么

`data/expanded/splits/train.jsonl`等文件每行一条样本：

- `inputs.image`定位图像；`q_rad`和`finger_q_m`保存关节与双指状态。
- `instruction`保存任务文字，`previous_result`保存上一控制调用的状态。
- `labels.token`和`token_id`表示抓取、搬运、放置或停止。
- `labels.goal`保存底座坐标下的目标TCP位置、四元数朝向和目标引用。
- `sample_id`、`episode_key`、`split`和`provenance`连接样本、回合、数据划分与来源。

例如抓取前的画面对应`<GRASP>`标签和抓取目标；完成搬运后的新画面可以对应`<PLACE>`及放置目标。当前标签用于控制类型与目标学习，控制参数预测可在后续增加对应监督。

## 结构化结果记录什么

- `metadata.json`：数据版本、样本数、划分及导出设置。
- `audit/command_outcomes.jsonl`：调用执行结果和阶段记录。
- `audit/negative_commands.jsonl`与`planning_failures.jsonl`：失败指令、规划原因及来源。
- `evidence/three_stage_control.json`：三阶段控制的配置与已完成记录。
- `evidence/control_comparison.json`：原控制器与新候选的任务结果、时间和运动指标。
- `evidence/identified_model.json`与`identification_report.json`：局部执行链模型、预测误差及验证设置。

图像与标签用于学习输入和目标，结构化结果用于阅读、分析和回溯实验。F系列的类别与初测结果见[初测概述](lightweight-results.md)。
