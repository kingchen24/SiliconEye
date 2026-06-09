"""
损失函数与跟踪模块
================
YOLO损失函数 (Classification + Box + DFL) 及其训练跟踪。
"""

import numpy as np
from typing import Dict, List, Optional
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F


class WaferLoss:
    """晶圆缺陷检测损失函数包装器

    封装YOLO的复合损失函数:
    - Box Loss: 边界框回归损失 (CIoU)
    - Cls Loss: 分类损失 (BCE)
    - DFL Loss: 分布焦点损失 (Distribution Focal Loss)

    同时提供类别/缺陷类型的权重调整，可针对罕见缺陷类型增加权重。
    """

    def __init__(
        self,
        num_classes: int = 8,
        class_weights: Optional[List[float]] = None,
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        dfl_weight: float = 1.5,
    ):
        """
        Args:
            num_classes: 类别数
            class_weights: 类别权重列表 (用于处理类别不平衡)
            box_weight: box loss权重
            cls_weight: classification loss权重
            dfl_weight: DFL loss权重
        """
        self.num_classes = num_classes
        self.class_weights = class_weights or [1.0] * num_classes
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.dfl_weight = dfl_weight

        # 类别统计 (用于动态权重调整)
        self.class_counts = defaultdict(int)

    def compute_class_balanced_weights(self, labels: List) -> torch.Tensor:
        """根据实际样本分布计算类别平衡权重"""
        counts = np.zeros(self.num_classes)
        for label_set in labels:
            if isinstance(label_set, torch.Tensor) and len(label_set) > 0:
                for cls_id in label_set[:, 0].long().tolist():
                    if 0 <= cls_id < self.num_classes:
                        counts[cls_id] += 1

        # 逆频率加权
        total = counts.sum()
        if total == 0:
            return torch.ones(self.num_classes)

        weights = total / (self.num_classes * (counts + 1))
        weights = np.clip(weights, 0.5, 5.0)  # 限制权重范围
        return torch.tensor(weights, dtype=torch.float32)

    def get_defect_weights(self) -> Dict[str, float]:
        """获取各类缺陷的权重配置

        针对Scratch、Donut等典型缺陷可适当提高权重。
        """
        return {
            "Center": 1.0,
            "Donut": 1.2,
            "Edge-Loc": 1.1,
            "Edge-Ring": 1.1,
            "Loc": 1.0,
            "Scratch": 1.3,      # 划痕缺陷适当加权
            "Random": 1.0,
            "Near-full": 0.9,
        }


class LossTracker:
    """损失值跟踪器

    记录并平滑各损失分量，支持移动平均和TensorBoard导出。
    """

    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.reset()

    def reset(self):
        """重置所有记录"""
        self.history: Dict[str, List[float]] = defaultdict(list)
        self.current: Dict[str, float] = {}
        self.epoch_history: Dict[str, List[float]] = defaultdict(list)

    def update(self, losses: Dict[str, float], batch_size: int = 1):
        """更新损失值

        Args:
            losses: 损失分量字典
            batch_size: 批次大小
        """
        for name, value in losses.items():
            self.history[name].append(value)
            self.current[name] = value

    def get_smoothed(self, window: int = None) -> Dict[str, float]:
        """获取移动平均平滑后的损失值"""
        if window is None:
            window = min(self.window_size, len(next(iter(self.history.values()), [])))

        smoothed = {}
        for name, values in self.history.items():
            if len(values) >= window:
                smoothed[name] = np.mean(values[-window:])
            elif len(values) > 0:
                smoothed[name] = np.mean(values)
            else:
                smoothed[name] = 0.0

        return smoothed

    def end_epoch(self, phase: str = "train"):
        """记录epoch结束时的平均损失"""
        smoothed = self.get_smoothed()
        for name, value in smoothed.items():
            self.epoch_history[f"{phase}_{name}"].append(value)

    def get_summary(self) -> Dict[str, List[float]]:
        """获取训练摘要"""
        return dict(self.epoch_history)
