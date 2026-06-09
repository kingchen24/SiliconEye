"""
模型部署与导出模块
=================
支持模型导出为ONNX/TorchScript/OpenVINO格式，
以及基于ONNX Runtime的高效推理引擎。
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np

import torch
import cv2


class ModelExporter:
    """模型导出器

    将训练好的YOLO模型导出为多种部署格式:
    - ONNX (跨平台推理)
    - TorchScript (PyTorch C++部署)
    - OpenVINO (Intel设备优化)
    - TensorRT (NVIDIA GPU加速)
    """

    SUPPORTED_FORMATS = ["onnx", "torchscript", "openvino", "tensorrt", "coreml"]

    def __init__(self, model_path: str, output_dir: str = "./runs/export"):
        """
        Args:
            model_path: 训练好的.pt模型路径
            output_dir: 导出文件输出目录
        """
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

    def export(
        self,
        format: str = "onnx",
        opset: int = 12,
        simplify: bool = True,
        half: bool = False,
        dynamic: bool = True,
        img_size: int = 640,
    ) -> str:
        """导出模型

        Args:
            format: 导出格式
            opset: ONNX opset版本
            simplify: 是否简化ONNX模型
            half: 是否导出FP16
            dynamic: 是否支持动态batch
            img_size: 输入图像尺寸

        Returns:
            导出文件路径
        """
        if format not in self.SUPPORTED_FORMATS:
            raise ValueError(f"不支持的格式: {format}，可选: {self.SUPPORTED_FORMATS}")

        from ultralytics import YOLO

        print(f"\n[模型导出] 格式: {format.upper()}")
        print(f"[模型导出] 源文件: {self.model_path}")

        model = YOLO(str(self.model_path))

        export_kwargs = {
            "format": format,
            "imgsz": img_size,
            "half": half,
        }

        if format == "onnx":
            export_kwargs["opset"] = opset
            export_kwargs["simplify"] = simplify
            export_kwargs["dynamic"] = dynamic
        elif format == "torchscript":
            export_kwargs["optimize"] = True

        try:
            export_path = model.export(**export_kwargs, project=str(self.output_dir))
            print(f"[模型导出] 成功! 输出: {export_path}")
            return str(export_path)
        except Exception as e:
            print(f"[模型导出] 失败: {e}")
            raise

    def export_all(self) -> Dict[str, str]:
        """导出所有支持的格式"""
        results = {}
        for fmt in ["onnx", "torchscript"]:
            try:
                path = self.export(format=fmt)
                results[fmt] = path
            except Exception as e:
                print(f"[跳过] {fmt}: {e}")
        return results


class ONNXInferenceEngine:
    """ONNX Runtime推理引擎

    基于ONNX Runtime的高效推理，支持CPU/GPU推理。
    """

    def __init__(
        self,
        onnx_path: str,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        device: str = "cpu",
    ):
        """
        Args:
            onnx_path: ONNX模型路径
            conf_thres: 置信度阈值
            iou_thres: NMS IoU阈值
            device: 推理设备 (cpu/cuda)
        """
        import onnxruntime as ort

        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        # 配置ONNX Runtime
        providers = []
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

        # 获取输入尺寸
        input_shape = self.session.get_inputs()[0].shape
        self.input_size = (input_shape[2], input_shape[3])  # (H, W)

        print(f"ONNX引擎: providers={providers}, input_size={self.input_size}")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """图像预处理"""
        # Resize
        img = cv2.resize(image, (self.input_size[1], self.input_size[0]))
        # HWC -> CHW, BGR -> RGB
        img = img[:, :, ::-1].transpose(2, 0, 1)
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        # Add batch dim
        img = np.expand_dims(img, axis=0)
        return img

    def infer(self, image: np.ndarray) -> np.ndarray:
        """执行推理

        Args:
            image: BGR格式numpy数组 (H, W, 3)

        Returns:
            outputs: ONNX模型输出
        """
        input_tensor = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        return outputs

    def postprocess(
        self,
        outputs: List[np.ndarray],
        original_shape: Tuple[int, int],
    ) -> List[Dict]:
        """后处理：解析输出为检测结果

        Args:
            outputs: ONNX模型原始输出
            original_shape: 原始图像尺寸 (H, W)

        Returns:
            detections: 检测结果列表
        """
        # ONNX输出直接就是后处理过的 [N, 6] 格式: [x1, y1, x2, y2, conf, cls]
        if len(outputs) > 0:
            predictions = outputs[0]
            orig_h, orig_w = original_shape

            detections = []
            for pred in predictions:
                x1, y1, x2, y2, conf, cls_id = pred

                if conf < self.conf_thres:
                    continue

                # 缩放回原始尺寸
                scale_x = orig_w / self.input_size[1]
                scale_y = orig_h / self.input_size[0]
                x1, x2 = x1 * scale_x, x2 * scale_x
                y1, y2 = y1 * scale_y, y2 * scale_y

                detections.append({
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": float(conf),
                    "class_id": int(cls_id),
                })

            return detections
        return []
