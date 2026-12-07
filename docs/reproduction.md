# 代码使用

代码、仿真数据与精简结果用于阅读研究实现、检查数据接口和继续开展实验。

## 环境与材料

历史运行环境为Linux/x86_64、RTX4090、Python3.12.4、PyTorch2.7.1、CUDA12.6、MuJoCo3.5.0、MuJoCo-Warp3.5.0.2、Warp1.11.0；各模块另使用NumPy、SciPy、Pillow和Ruckig等依赖。

完整运行依次准备固定版本的机器人素材、场景、模型与分词器。[来源记录](../evidence/source_versions.json)给出版本，[上游入口](../THIRD_PARTY.md)用于获取外部材料。

## 代码入口

- `simulation/viola_gpu/`：仿真、场景、控制、辨识和数据平台。
- `simulation/viola_sim/`：运动学、任务判定、场景生成和策略适配。
- `data/`：首版与扩充版仿真观测和监督标签。
- `evidence/`：已有实验结果与来源信息。

在仓库根目录读取扩充数据：

```python
import sys
sys.path.insert(0, 'simulation/viola_gpu/control_dataset')
from dataset import ControlDataset
dataset = ControlDataset('data/expanded', 'train')
sample = dataset[0]
print(len(dataset), sample['inputs']['image'].shape)
```

查看已有控制配置和数据准备流程：

```bash
python simulation/viola_gpu/staged_control/rollout.py --show-config
python simulation/viola_gpu/control_dataset_expansion/prepare.py --describe
```

## 版本与结果

历史入口通过源码与场景摘要定位实验版本，完整组合按种子和实际模型/参数版本登记。先查询完成记录，再执行缺失组合；成功与失败一并复用。

本次整理调整默认路径与机器相关文字，保留算法和参数。[文件清单](../publication-manifest.json)记录复制来源与候选摘要。继续实验时先核对环境、场景和源码版本，历史结果对应各自原运行版本。

本轮已完成语法、数据文件、站内链接、图像路径/尺寸和摘要检查；配置查看与流程describe入口已执行成功。PyTorch批量读取沿用原实验环境中保存的核对记录。
