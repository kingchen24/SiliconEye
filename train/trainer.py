"""
训练Pipeline主控模块
===================
封装完整的训练流程：数据加载 -> 模型初始化 -> 训练循环 -> 验证 -> 保存。
支持早停、学习率调度、混合精度训练、梯度裁剪和TensorBoard可视化。
"""

import os
import time
import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Callable, Any
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from ..data.dataset import WMDataset, create_dataloaders
from ..data.augmentation import get_augmentation_pipeline
from ..models.yolo_detector import YOLODetector, create_model
from .loss import LossTracker
from .validator import Validator


class Trainer:
    """晶圆缺陷检测训练器

    统一管理训练全流程，包括：
    - 数据集创建与数据增强
    - 模型构建与配置
    - 训练循环与验证
    - 早停(early stopping)
    - 学习率调度
    - 混合精度训练(AMP)
    - 梯度裁剪
    - TensorBoard日志
    - Checkpoint管理
    """

    def __init__(
        self,
        config: Dict[str, Any],
        resume_from: Optional[str] = None,
    ):
        """
        Args:
            config: 完整配置字典 (从config.yaml加载)
            resume_from: 从checkpoint恢复训练的路径
        """
        self.config = config
        self.resume_from = resume_from

        # 解析配置
        self.data_cfg = config["dataset"]
        self.aug_cfg = config.get("augmentation", {})
        self.model_cfg = config["model"]
        self.train_cfg = config["train"]
        self.eval_cfg = config.get("eval", {})
        self.output_cfg = config["output"]

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Trainer] 设备: {self.device}")

        # 创建输出目录
        self._init_output_dirs()

        # TensorBoard Writer
        self.writer = None
        if config.get("logging", {}).get("tensorboard", True):
            self.writer = SummaryWriter(self.output_cfg["tensorboard_dir"])

        # 初始化组件
        self.model: Optional[YOLODetector] = None
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.test_loader: Optional[DataLoader] = None
        self.loss_tracker = LossTracker()
        self.validator = Validator(
            conf_thres=self.eval_cfg.get("conf_thres", 0.25),
            iou_thres=self.eval_cfg.get("iou_thres", 0.45),
        )

        # 训练状态
        self.current_epoch = 0
        self.best_score = 0.0
        self.best_epoch = 0
        self.no_improve_count = 0
        self.scaler = GradScaler(enabled=self.train_cfg.get("amp", True))

    def _init_output_dirs(self):
        """创建输出目录"""
        for key, path in self.output_cfg.items():
            Path(path).mkdir(parents=True, exist_ok=True)

    def setup(self):
        """初始化数据加载器和模型"""
        print("\n[Setup] 初始化数据集...")
        self._setup_data()

        print("\n[Setup] 初始化模型...")
        self._setup_model()

    def _setup_data(self):
        """配置数据加载器"""
        transform_train = get_augmentation_pipeline(
            img_size=self.model_cfg.get("input_size", [640, 640])[0],
            stage="train",
            aug_config=self.aug_cfg.get("train", {}),
        )
        transform_val = get_augmentation_pipeline(
            img_size=self.model_cfg.get("input_size", [640, 640])[0],
            stage="val",
        )

        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(
            data_root=self.data_cfg["root"],
            wafer_size=tuple(self.data_cfg.get("wafer_size", [96, 96])),
            batch_size=self.train_cfg["batch_size"],
            workers=self.train_cfg.get("workers", 4),
            split_ratio=tuple(self.data_cfg.get("split_ratio", [0.70, 0.15, 0.15])),
            transform_train=transform_train,
            transform_val=transform_val,
            cache_images=True,
        )

    def _setup_model(self):
        """配置模型"""
        self.model = create_model(
            model_name=self.model_cfg.get("name", "yolo11n"),
            num_classes=self.data_cfg["num_classes"],
            class_names=self.data_cfg["class_names"],
            pretrained=self.model_cfg.get("pretrained", True),
        )

        if self.resume_from:
            self.model.load_weights(self.resume_from)
            print(f"[Setup] 从 {self.resume_from} 恢复模型")

    def train(self) -> Dict[str, Any]:
        """执行完整训练流程 (使用Ultralytics训练引擎)"""
        print(f"\n{'#'*60}")
        print(f"# 开始晶圆缺陷检测模型训练")
        print(f"# 模型: {self.model.model_name}")
        print(f"# 数据集: {self.data_cfg['name']}")
        print(f"# 类别数: {self.data_cfg['num_classes']}")
        print(f"{'#'*60}\n")

        start_time = time.time()

        # 准备YOLO格式的数据集配置
        data_yaml = self._prepare_yolo_data()

        # 使用Ultralytics训练引擎
        results = self.model.train(
            data_yaml=data_yaml,
            epochs=self.train_cfg["epochs"],
            batch_size=self.train_cfg["batch_size"],
            img_size=self.model_cfg.get("input_size", [640, 640])[0],
            lr0=self.train_cfg.get("lr0", 0.001),
            lrf=self.train_cfg.get("lrf", 0.01),
            optimizer=self.train_cfg.get("optimizer", "AdamW"),
            weight_decay=self.train_cfg.get("weight_decay", 0.0005),
            momentum=self.train_cfg.get("momentum", 0.937),
            warmup_epochs=self.train_cfg.get("warmup_epochs", 3),
            cos_lr=self.train_cfg.get("cos_lr", True),
            close_mosaic=self.train_cfg.get("close_mosaic", 10),
            label_smoothing=self.train_cfg.get("label_smoothing", 0.0),
            amp=self.train_cfg.get("amp", True),
            workers=self.train_cfg.get("workers", 4),
            project=self.output_cfg["weight_dir"],
            name="train",
        )

        elapsed = time.time() - start_time

        # 保存训练结果
        train_summary = {
            "model": self.model.model_name,
            "dataset": self.data_cfg["name"],
            "num_classes": self.data_cfg["num_classes"],
            "epochs": self.train_cfg["epochs"],
            "training_time": f"{elapsed/60:.1f} min",
            "metrics": results,
        }

        summary_path = Path(self.output_cfg["result_dir"]) / "train_summary.json"
        with open(summary_path, "w") as f:
            json.dump({k: str(v) if not isinstance(v, (int, float, bool, list, dict, type(None)))
                       else v for k, v in train_summary.items()},
                      f, indent=2, ensure_ascii=False)

        print(f"\n训练完成! 耗时: {elapsed/60:.1f} 分钟")
        return train_summary

    def _prepare_yolo_data(self) -> str:
        """将WM-811K数据集转换为YOLO格式目录结构"""
        import cv2

        data_root = Path(self.data_cfg.get("yolo_data_dir", "./data/WM811K_YOLO"))
        data_root.mkdir(parents=True, exist_ok=True)

        # 基于已有的dataloader创建YOLO格式数据
        # 这里复用在_setup_data中创建的数据集
        if self.train_loader is None:
            self._setup_data()

        # 导出图像和标签到YOLO格式
        for split, loader, split_name in [
            (self.train_loader.dataset, None, "train"),
            (self.val_loader.dataset, None, "val"),
            (self.test_loader.dataset, None, "test"),
        ]:
            img_dir = data_root / "images" / split_name
            lbl_dir = data_root / "labels" / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            # 导出样本
            dataset = self.train_loader.dataset if split_name == "train" else \
                      self.val_loader.dataset if split_name == "val" else \
                      self.test_loader.dataset

            for idx in range(len(dataset)):
                img_tensor, labels_tensor = dataset[idx]  # (C,H,W), (N,5)

                # 保存图像
                img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                img_path = img_dir / f"wafer_{idx:06d}.jpg"
                cv2.imwrite(str(img_path), img_np)

                # 保存标签 (YOLO格式: class_id cx cy w h)
                if len(labels_tensor) > 0:
                    lbl_path = lbl_dir / f"wafer_{idx:06d}.txt"
                    with open(lbl_path, "w") as f:
                        for label in labels_tensor:
                            line = " ".join(f"{x:.6f}" for x in label.tolist())
                            f.write(line + "\n")

                if idx % 500 == 0 and idx > 0:
                    print(f"  [{split_name}] 已处理 {idx}/{len(dataset)} 个样本")

            print(f"[{split_name}] 导出完成: {img_dir}, {lbl_dir}")

        # 创建data.yaml
        data_yaml = data_root / "data.yaml"
        config = {
            "path": str(data_root.absolute()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": self.data_cfg["num_classes"],
            "names": {i: name for i, name in enumerate(self.data_cfg["class_names"])},
        }
        with open(data_yaml, "w") as f:
            import yaml
            yaml.dump(config, f, default_flow_style=False)

        print(f"\nYOLO格式数据集已创建: {data_yaml}")
        return str(data_yaml)

    def evaluate(self, split: str = "test") -> Dict:
        """评估模型性能"""
        print(f"\n[Evaluation] 在 {split} 集上评估...")

        if self.model is None:
            raise RuntimeError("模型未初始化，请先调用 setup()")

        # 使用YOLO验证
        data_yaml = self._prepare_yolo_data()
        metrics = self.model.validate(data_yaml=data_yaml)

        print(f"\n评估结果:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

        return metrics

    def get_training_summary(self) -> Dict:
        """获取训练摘要"""
        return {
            "model": self.model.model_name if self.model else "N/A",
            "dataset": self.data_cfg["name"],
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "device": str(self.device),
        }
