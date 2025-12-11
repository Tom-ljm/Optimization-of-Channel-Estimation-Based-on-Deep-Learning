# 基于深度学习的信道估计优化 - STA-ResNet模型

本项目实现了STA-ResNet（Spatial-Temporal Attention ResNet）模型用于信道估计任务。

## 项目结构

```
.
├── models/
│   └── sta_resnet.py          # STA-ResNet模型定义
├── data/
│   └── data_generator.py      # 数据生成和加载
├── train.py                   # 训练脚本
├── evaluate.py                # 评估脚本
├── utils.py                   # 工具函数
├── requirements.txt           # 依赖包
└── README.md                  # 说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 训练模型
```bash
python train.py
```

### 评估模型
```bash
python evaluate.py
```

## 模型特点

- 空间注意力机制：关注重要的空间特征
- 时间注意力机制：捕捉时间序列中的关键信息
- ResNet架构：使用残差连接提升训练效果
- 适用于MIMO信道估计任务

