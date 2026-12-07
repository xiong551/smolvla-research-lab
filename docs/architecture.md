# SmolVLA 架构与数据流

本页依据[原论文](https://arxiv.org/abs/2506.01844)、[官方介绍](https://github.com/huggingface/blog/blob/main/smolvla.md)及固定版本代码，梳理从观测到连续动作的路径。

## 从观测到动作

1. 相机图像经过尺寸和像素处理，由视觉编码器与连接器形成视觉token；任务文本经分词形成文本token，机器人状态经投影参与条件表示。
2. 视觉语言主干处理当前观测与任务，形成动作专家读取的表示。前缀、状态、位置索引和掩码共同决定信息组织方式。
3. 动作专家使用Flow Matching：从带噪动作序列开始，反复预测更新方向并积分，生成连续动作块。
4. 后处理得到实际动作维度并反归一化；执行端按队列取出动作，获取新观测后继续预测。

动作块长度表示每次生成多少个动作，积分步数表示生成动作时更新多少次，执行前缀表示更新观测前执行多少个动作。

## 模块连接

视觉语言部分理解观测与任务，动作专家把这些条件转为连续动作。自注意力处理动作序列内部关系，交叉注意力读取观测表示；二者在动作专家中交替组织。代码入口为[策略与流匹配实现](https://github.com/huggingface/lerobot/blob/45cca1a6ba368cf29cc8b4e0f49a1db875d15f61/src/lerobot/policies/smolvla/modeling_smolvla.py)和[专家连接实现](https://github.com/huggingface/lerobot/blob/45cca1a6ba368cf29cc8b4e0f49a1db875d15f61/src/lerobot/policies/smolvla/smolvlm_with_expert.py)。

## 训练与推理

训练用示范动作构造噪声插值与向量场监督，学习给定观测时怎样更新动作。推理从随机噪声开始，依据当前观测和已学向量场完成积分。同一动作块的多次积分可以复用观测相关的前缀计算。

原生效率设计包括视觉token压缩、保留部分视觉语言层、较窄的动作专家、缓存、动作块及异步调度。异步组织让预测与执行重叠；评估时分别观察模型计算延迟、完整回合耗时和任务吞吐。

## 固定配置例子

已保存的基础检查点配置为16层视觉语言主干、0.75专家宽度倍率、50步动作块、10步生成积分。[基础检查点](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)和[版本记录](../evidence/source_versions.json)提供对应配置。

基础检查点、LIBERO权重和Viola任务特训权重分别使用自己的输入与动作配置。当前项目在RTX4090工作站完成推理与仿真研究；Jetson设备核验与部署评估列入后续硬件工作。
