"""
YOLOv11 晶圆缺陷检测模型
=======================
基于Ultralytics YOLO框架构建的晶圆缺陷检测器。
支持训练、验证、推理和模型导出。
"""

import os
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np

import torch
import torch.nn as nn
from ultralytics import YOLO


class YOLODetector:
    """YOLOv11 晶圆缺陷检测器

    封装Ultralytics YOLO模型，提供统一的训练/推理接口。

    支持模型:
        - yolo11n (nano)
        - yolo11s (small)
        - yolo11m (medium)
        - yolo11l (large)
        - yolo11x (xlarge)
    """

    SUPPORTED_MODELS = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"]

    def __init__(
        self,
        model_name: str = "yolo11n",
        num_classes: int = 8,
        class_names: List[str] = None,
        pretrained: bool = True,
        device: str = "0",
    ):
        """
        Args:
            model_name: 模型名称 (yolo11n/s/m/l/x)
            num_classes: 缺陷类别数
            class_names: 类别名称列表
            pretrained: 是否加载COCO预训练权重
            device: 计算设备 ('0'=GPU0, 'cpu'=CPU)
        """
        if model_name not in self.SUPPORTED_MODELS:
            # 尝试yolov8作为fallback
            fallback = model_name.replace("yolo11", "yolov8")
            if fallback not in [m.replace("yolo11", "yolov8") for m in self.SUPPORTED_MODELS]:
                print(f"[警告] 未知模型 {model_name}，使用 yolo11n")
                model_name = "yolo11n"

        self.model_name = model_name
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.device = self._resolve_device(device)

        # 构建模型
        self.model = self._build_model(pretrained)

        # 训练状态
        self.is_trained = False
        self.best_metric = 0.0

    def _resolve_device(self, device: str) -> str:
        """解析计算设备"""
        if device == "-1" or device.lower() == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            try:
                device_id = int(device)
                if device_id >= torch.cuda.device_count():
                    return "0"
                return str(device_id)
            except ValueError:
                return "0"
        return "cpu"

    def _build_model(self, pretrained: bool) -> YOLO:
        """构建YOLO模型"""
        model_spec = f"{self.model_name}.pt" if pretrained else f"{self.model_name}.yaml"

        try:
            model = YOLO(model_spec)
            print(f"模型初始化: {self.model_name} (预训练={pretrained})")
        except Exception as e:
            print(f"[警告] 加载{model_spec}失败: {e}")
            print(f"尝试从YAML创建模型...")
            # 创建临时yaml配置
            yaml_path = self._create_model_yaml()
            model = YOLO(yaml_path)
            print(f"从YAML配置创建模型完成")

        return model

    def _create_model_yaml(self) -> str:
        """创建YOLO模型配置YAML"""
        config = {
            "path": self.model_name,
            "nc": self.num_classes,
            "names": {i: name for i, name in enumerate(self.class_names)},
            "scales": {
                "n": [0.33, 0.25, 2.0],
                "s": [0.50, 0.50, 2.0],
                "m": [0.67, 0.75, 1.5],
                "l": [1.00, 1.00, 1.0],
                "x": [1.00, 1.25, 1.0],
            },
        }

        yaml_path = Path("./runs") / f"{self.model_name}_config.yaml"
        yaml_path.parent.mkdir(parents=True, exist_ok=True)

        with open(yaml_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        return str(yaml_path)

    def _create_data_yaml(self, data_dir: str, output_path: str = None) -> str:
        """创建数据集配置YAML (YOLO格式)"""
        data_config = {
            "path": str(Path(data_dir).absolute()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": self.num_classes,
            "names": {i: name for i, name in enumerate(self.class_names)},
        }

        if output_path is None:
            output_path = Path("./runs") / "dataset_config.yaml"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            yaml.dump(data_config, f, default_flow_style=False)

        return str(output_path)

    def train(
        self,
        data_yaml: str = None,
        data_dir: str = None,
        epochs: int = 150,
        batch_size: int = 16,
        img_size: int = 640,
        lr0: float = 0.001,
        lrf: float = 0.01,
        optimizer: str = "AdamW",
        weight_decay: float = 0.0005,
        momentum: float = 0.937,
        warmup_epochs: int = 3,
        cos_lr: bool = True,
        close_mosaic: int = 10,
        label_smoothing: float = 0.0,
        amp: bool = True,
        workers: int = 4,
        project: str = "./runs/train",
        name: str = "wafer_defect",
        **kwargs,
    ) -> Dict:
        """训练模型

        Args:
            data_yaml: YOLO格式数据集配置文件路径
            data_dir: 数据集目录 (自动生成data_yaml)
            epochs: 训练轮数
            batch_size: 批次大小
            img_size: 输入图像尺寸
            lr0: 初始学习率
            lrf: 最终学习率因子
            optimizer: 优化器 (AdamW/SGD/Adam)
            weight_decay: 权重衰减
            momentum: SGD动量
            warmup_epochs: warmup轮数
            cos_lr: 余弦退火调度
            close_mosaic: 最后N轮关闭mosaic
            label_smoothing: 标签平滑
            amp: 混合精度训练
            workers: 数据加载worker数
            project: 输出项目目录
            name: 实验名称
            **kwargs: 其他ultralytics训练参数

        Returns:
            results: 训练结果字典
        """
        # 准备数据配置
        if data_yaml is None and data_dir is not None:
            data_yaml = self._create_data_yaml(data_dir)

        if data_yaml is None:
            # 使用预设的晶圆缺陷数据配置
            data_yaml = self._create_preset_data_config()

        print(f"\n{'='*60}")
        print(f"开始训练 {self.model_name}")
        print(f"数据集配置: {data_yaml}")
        print(f"训练轮数: {epochs} | 批次大小: {batch_size}")
        print(f"学习率: {lr0} -> {lr0*lrf:.6f} | 优化器: {optimizer}")
        print(f"图像尺寸: {img_size} | AMP: {amp}")
        print(f"{'='*60}\n")

        # 训练
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            lr0=lr0,
            lrf=lrf,
            optimizer=optimizer,
            weight_decay=weight_decay,
            momentum=momentum,
            warmup_epochs=warmup_epochs,
            cos_lr=cos_lr,
            close_mosaic=close_mosaic,
            label_smoothing=label_smoothing,
            amp=amp,
            workers=workers,
            device=self.device,
            project=project,
            name=name,
            exist_ok=True,
            pretrained=True,
            **kwargs,
        )

        self.is_trained = True

        # 提取最佳指标
        if hasattr(results, "results_dict"):
            self.best_metric = results.results_dict.get("metrics/mAP50-95(B)", 0.0)

        return self._format_results(results)

    def _create_preset_data_config(self) -> str:
        """创建预设的晶圆缺陷数据集配置"""
        config = {
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": self.num_classes,
            "names": {i: name for i, name in enumerate(self.class_names)},
        }
        yaml_path = Path("./runs") / "wafer_dataset_config.yaml"
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        return str(yaml_path)

    def validate(self, data_yaml: str = None, **kwargs) -> Dict:
        """验证/评估模型

        Args:
            data_yaml: 数据集配置
            **kwargs: 验证参数

        Returns:
            metrics: 评估指标字典
        """
        if data_yaml is None:
            data_yaml = self._create_preset_data_config()

        results = self.model.val(
            data=data_yaml,
            device=self.device,
            **kwargs,
        )
        return self._format_results(results)

    def predict(
        self,
        source: Union[str, np.ndarray, List],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        save: bool = False,
        project: str = "./runs/predict",
        name: str = "results",
        **kwargs,
    ) -> List:
        """推理预测

        Args:
            source: 输入源 (图像路径/数组/目录)
            conf_thres: 置信度阈值
            iou_thres: NMS IoU阈值
            max_det: 最大检测数
            save: 是否保存结果
            project: 输出路径
            name: 实验名称

        Returns:
            results: 检测结果列表
        """
        results = self.model.predict(
            source=source,
            conf=conf_thres,
            iou=iou_thres,
            max_det=max_det,
            save=save,
            project=project,
            name=name,
            device=self.device,
            **kwargs,
        )
        return results

    def export(
        self,
        format: str = "onnx",
        output_dir: str = "./runs/export",
        **kwargs,
    ) -> str:
        """导出模型

        Args:
            format: 导出格式 (onnx/torchscript/openvino/tensorrt/coreml)
            output_dir: 输出目录
            **kwargs: 导出参数

        Returns:
            export_path: 导出模型文件路径
        """
        export_path = self.model.export(
            format=format,
            project=output_dir,
            **kwargs,
        )
        print(f"模型已导出到: {export_path}")
        return export_path

    def load_weights(self, weight_path: str):
        """加载模型权重"""
        self.model = YOLO(weight_path)
        self.is_trained = True
        print(f"加载权重: {weight_path}")

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        info = self.model.info()
        return {
            "model_name": self.model_name,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "device": self.device,
            "is_trained": self.is_trained,
            "model_info": info,
        }

    def _format_results(self, results) -> Dict:
        """格式化训练/验证结果"""
        if results is None:
            return {}

        if hasattr(results, "results_dict"):
            metrics = results.results_dict
        elif isinstance(results, dict):
            metrics = results
        else:
            return {}

        # 提取关键指标
        key_metrics = {}
        metric_map = {
            "metrics/precision(B)": "precision",
            "metrics/recall(B)": "recall",
            "metrics/mAP50(B)": "mAP50",
            "metrics/mAP50-95(B)": "mAP50_95",
        }

        for src_key, dst_key in metric_map.items():
            if src_key in metrics:
                key_metrics[dst_key] = round(metrics[src_key], 4)

        # 按类别指标
        for cid, cname in enumerate(self.class_names):
            ap50_key = f"metrics/mAP50/{cname}"
            if ap50_key in metrics:
                key_metrics[f"AP50_{cname}"] = round(metrics[ap50_key], 4)

        return key_metrics


def create_model(
    model_name: str = "yolo11n",
    num_classes: int = 8,
    class_names: List[str] = None,
    pretrained: bool = True,
    device: str = "0",
) -> YOLODetector:
    """工厂函数：创建YOLODetector实例"""
    return YOLODetector(
        model_name=model_name,
        num_classes=num_classes,
        class_names=class_names,
        pretrained=pretrained,
        device=device,
    )
