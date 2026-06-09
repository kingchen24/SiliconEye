"""
验证器模块
=========
训练过程中的验证、早停检测、模型选择。
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch
from torch.utils.data import DataLoader


class Validator:
    """模型验证器

    负责验证集评估、早停检测、以及最佳模型保存决策。
    """

    def __init__(
        self,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        patience: int = 20,
        min_delta: float = 0.001,
    ):
        """
        Args:
            conf_thres: 置信度阈值
            iou_thres: NMS IoU阈值
            patience: 早停patience
            min_delta: 最小改进阈值
        """
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.patience = patience
        self.min_delta = min_delta

        # 早停状态
        self.best_score = 0.0
        self.best_epoch = 0
        self.no_improve_count = 0
        self.should_stop = False

        # 指标历史
        self.metrics_history: Dict[str, List[float]] = defaultdict(list)

    def reset(self):
        """重置验证器状态"""
        self.best_score = 0.0
        self.best_epoch = 0
        self.no_improve_count = 0
        self.should_stop = False
        self.metrics_history.clear()

    def evaluate(
        self,
        model,
        dataloader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """执行验证

        Args:
            model: YOLO模型
            dataloader: 验证集DataLoader
            epoch: 当前epoch

        Returns:
            metrics: 验证指标字典
        """
        # 使用YOLO内置验证
        # 由于我们使用ultralytics，验证由YOLO框架处理
        # 这里主要用于早停决策

        return {}

    def check_early_stop(self, current_score: float, epoch: int) -> bool:
        """检查是否需要早停

        Args:
            current_score: 当前验证分数 (mAP50-95)
            epoch: 当前epoch

        Returns:
            should_stop: 是否应该停止训练
        """
        if current_score > self.best_score + self.min_delta:
            self.best_score = current_score
            self.best_epoch = epoch
            self.no_improve_count = 0
            self.should_stop = False
            return False
        else:
            self.no_improve_count += 1
            if self.no_improve_count >= self.patience:
                self.should_stop = True
                print(f"\n[早停] 连续 {self.patience} 轮无改进，在第 {epoch} 轮停止")
                print(f"[早停] 最佳分数: {self.best_score:.4f} (第 {self.best_epoch} 轮)")
                return True
            return False

    def is_best(self, current_score: float) -> bool:
        """判断当前是否为最佳模型"""
        return current_score > self.best_score + self.min_delta

    def update_metrics(self, metrics: Dict[str, float]):
        """更新指标历史"""
        for name, value in metrics.items():
            self.metrics_history[name].append(value)

    def get_best_metrics(self) -> Dict[str, float]:
        """获取最佳指标"""
        best = {}
        for name, values in self.metrics_history.items():
            if values:
                best[name] = max(values)
        return best
