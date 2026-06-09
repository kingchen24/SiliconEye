# 晶圆缺陷智能检测系统 (Wafer Defect Intelligent Detection System)

> 基于 PyTorch + YOLOv11 + OpenCV，面向 WM-811K 晶圆数据集的缺陷检测与分类系统。

---

## 项目结构

```
wafer_defect_detection/
├── config/
│   └── config.yaml              # 全局配置文件
├── data/
│   ├── __init__.py
│   ├── dataset.py               # WM-811K 数据集加载器
│   ├── augmentation.py          # 数据增强流水线
│   └── preprocess.py            # 晶圆图预处理 & bbox生成
├── models/
│   ├── __init__.py
│   └── yolo_detector.py         # YOLOv11 检测模型封装
├── train/
│   ├── __init__.py
│   ├── trainer.py               # 训练Pipeline主控
│   ├── loss.py                  # 损失函数 & Loss追踪
│   └── validator.py             # 验证器 & 早停机制
├── inference/
│   ├── __init__.py
│   ├── detector.py              # 推理引擎
│   └── deploy.py                # 模型导出 (ONNX/TorchScript)
├── utils/
│   ├── __init__.py
│   ├── visualize.py             # 可视化分析模块
│   ├── metrics.py               # 评估指标计算
│   └── logger.py                # 日志系统
├── main.py                      # 统一入口脚本
├── requirements.txt
└── README.md
```

---

## 快速开始

### 1. 环境安装

```bash
# Python 3.10+ 推荐
pip install -r requirements.txt
```

### 2. 演示模式 (无需数据集，使用模拟数据快速验证)

```bash
python main.py demo
```

此命令将自动完成：模拟数据生成 → 训练(15轮) → 评估 → 推理 → 可视化报告 全流程。

### 3. 完整训练

```bash
# 使用 WM-811K 数据集训练 (数据自动转为 YOLO 格式)
python main.py train

# 从断点恢复
python main.py train --resume runs/weights/train/weights/last.pt
```

### 4. 模型评估

```bash
python main.py eval --weights runs/weights/train/weights/best.pt --visualize
```

### 5. 推理预测

```bash
# 单张推理
python main.py infer --weights runs/weights/train/weights/best.pt --source wafer.jpg

# 批量推理文件夹
python main.py infer --weights runs/weights/train/weights/best.pt --source data/test_images/
```

### 6. 模型导出

```bash
# 导出ONNX
python main.py export --weights runs/weights/train/weights/best.pt --format onnx

# 导出所有格式
python main.py export --weights runs/weights/train/weights/best.pt --format all
```

---

## 核心功能

### 数据集处理
- **WM-811K 加载**: 支持 pickle/numpy 格式，自动解析 wafer bin map
- **模拟数据生成**: 内置 8 种缺陷模式生成器 (Center, Donut, Edge-Loc, Edge-Ring, Loc, Scratch, Random, Near-full)
- **YOLO 格式转换**: 通过连通域分析自动生成缺陷边界框
- **数据增强**: HSV 扰动、旋转变换、随机翻转、Mosaic/MixUp

### 模型架构
- **YOLOv11**: 支持 nano/small/medium/large/xlarge 全系列
- **预训练权重**: COCO 预训练迁移学习
- **自定义检测头**: 适配 8 类晶圆缺陷

### 训练 Pipeline
- **混合精度训练** (AMP)
- **余弦退火学习率**
- **早停机制** (Early Stopping)
- **梯度裁剪**
- **TensorBoard 可视化**

### 推理部署
- **Python API**: 单张/批量推理
- **ONNX Runtime**: 跨平台高效推理
- **TorchScript**: PyTorch C++ 部署
- **结果可视化**: 自动标注检测框

### 评估指标
- mAP@0.5 / mAP@0.5:0.95
- Precision / Recall / F1-Score
- 混淆矩阵 (逐类别)
- PR 曲线

---

## 配置说明

编辑 `config/config.yaml` 调整参数：

```yaml
model:
  name: "yolo11n"          # 模型: yolo11n/s/m/l/x
  pretrained: true

train:
  epochs: 150              # 训练轮数
  batch_size: 16           # 批次大小
  lr0: 0.001              # 初始学习率
  optimizer: "AdamW"       # 优化器
  amp: true               # 混合精度

dataset:
  root: "./data/WM811K"   # WM-811K 数据路径
  num_classes: 8
  wafer_size: [96, 96]
```

---

## 依赖

| 组件 | 版本 | 用途 |
|------|------|------|
| PyTorch | ≥ 2.0.0 | 深度学习框架 |
| Ultralytics | ≥ 8.2.0 | YOLO 训练/推理框架 |
| OpenCV | ≥ 4.8.0 | 图像处理 |
| Albumentations | ≥ 1.4.0 | 数据增强 |
| Matplotlib / Seaborn | ≥ 3.7 | 可视化 |
| ONNX Runtime | ≥ 1.16 | 模型部署推理 |
| TensorBoard | ≥ 2.14 | 训练监控 |

---

## 输出示例

训练完成后，`runs/` 目录下生成：

```
runs/
├── weights/          # 模型权重 (.pt)
├── tensorboard/      # TensorBoard 日志
├── results/          # 评估指标 & 可视化
│   ├── train_summary.json
│   └── demo_viz/
├── logs/             # 训练日志
├── export/           # 导出模型 (.onnx)
└── inference/        # 推理结果图像
```
