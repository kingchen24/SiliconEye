"""
晶圆缺陷检测推理引擎
===================
提供单张/批量推理接口，支持YOLO模型和ONNX模型。
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
from dataclasses import dataclass, field
import time

import torch
from ultralytics import YOLO


@dataclass
class DetectionResult:
    """单个检测结果"""
    bbox: List[float]           # [x1, y1, x2, y2] 像素坐标
    class_id: int               # 缺陷类别ID
    class_name: str             # 缺陷类别名称
    confidence: float           # 置信度
    bbox_normalized: List[float] = field(default_factory=list)  # 归一化坐标

    def to_dict(self) -> Dict:
        return {
            "bbox": self.bbox,
            "bbox_normalized": self.bbox_normalized,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class ImageResult:
    """单张图像的检测结果"""
    image_path: str
    detections: List[DetectionResult] = field(default_factory=list)
    inference_time: float = 0.0
    image_shape: Tuple[int, int] = (0, 0)

    @property
    def num_defects(self) -> int:
        return len(self.detections)

    @property
    def defect_types(self) -> List[str]:
        return list(set(d.class_name for d in self.detections))

    def to_dict(self) -> Dict:
        return {
            "image_path": self.image_path,
            "image_shape": self.image_shape,
            "inference_time_ms": round(self.inference_time * 1000, 2),
            "num_defects": self.num_defects,
            "defect_types": self.defect_types,
            "detections": [d.to_dict() for d in self.detections],
        }


class WaferDefectDetector:
    """晶圆缺陷检测推理器

    支持:
    - YOLO .pt 模型推理
    - ONNX Runtime推理
    - 批量图像推理
    - 结果可视化
    - JSON报告生成
    """

    CLASS_NAMES = [
        "Center", "Donut", "Edge-Loc", "Edge-Ring",
        "Loc", "Scratch", "Random", "Near-full"
    ]

    def __init__(
        self,
        model_path: str,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        device: str = "0",
        half: bool = False,
    ):
        """
        Args:
            model_path: 模型权重路径 (.pt 或 .onnx)
            conf_thres: 置信度阈值
            iou_thres: NMS IoU阈值
            max_det: 最大检测数
            device: 推理设备
            half: 是否使用FP16推理
        """
        self.model_path = Path(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.max_det = max_det
        self.device = device
        self.half = half and device != "cpu"

        self.is_onnx = self.model_path.suffix == ".onnx"
        self.model = None
        self.onnx_engine = None

        self._load_model()

    def _load_model(self):
        """加载模型"""
        if self.is_onnx:
            from .deploy import ONNXInferenceEngine
            self.onnx_engine = ONNXInferenceEngine(
                str(self.model_path),
                conf_thres=self.conf_thres,
                iou_thres=self.iou_thres,
            )
            print(f"ONNX模型已加载: {self.model_path}")
        else:
            self.model = YOLO(str(self.model_path))
            if self.half and torch.cuda.is_available():
                self.model.model.half()
            print(f"YOLO模型已加载: {self.model_path}")

    def detect(
        self,
        source: Union[str, np.ndarray],
        save: bool = False,
        save_dir: str = "./runs/inference",
    ) -> Union[ImageResult, List[ImageResult]]:
        """执行检测推理

        Args:
            source: 输入 (图像路径/NumPy数组/目录路径)
            save: 是否保存带标注的图像
            save_dir: 保存目录

        Returns:
            检测结果
        """
        # 处理输入
        if isinstance(source, np.ndarray):
            return self._detect_single(source, save, save_dir)
        elif isinstance(source, str):
            src_path = Path(source)
            if src_path.is_dir():
                return self._detect_batch(source, save, save_dir)
            else:
                image = cv2.imread(str(src_path))
                if image is None:
                    raise FileNotFoundError(f"无法读取图像: {source}")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                return self._detect_single(image, save, save_dir, img_path=str(src_path))
        else:
            raise TypeError(f"不支持的输入类型: {type(source)}")

    def _detect_single(
        self,
        image: np.ndarray,
        save: bool = False,
        save_dir: str = "./runs/inference",
        img_path: str = "unknown",
    ) -> ImageResult:
        """单张图像推理"""
        h, w = image.shape[:2]
        t_start = time.time()

        results = self.model(
            image,
            conf=self.conf_thres,
            iou=self.iou_thres,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )

        inference_time = time.time() - t_start

        # 解析结果
        detections = []
        if len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])

                    detections.append(DetectionResult(
                        bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        bbox_normalized=[x1/w, y1/h, x2/w, y2/h],
                        class_id=cls_id,
                        class_name=self.CLASS_NAMES[cls_id] if cls_id < len(self.CLASS_NAMES) else f"class_{cls_id}",
                        confidence=conf,
                    ))

        result = ImageResult(
            image_path=img_path,
            detections=detections,
            inference_time=inference_time,
            image_shape=(h, w),
        )

        # 保存结果
        if save and len(detections) > 0:
            self._save_annotated_image(image.copy(), detections, save_dir, img_path)

        return result

    def _detect_batch(
        self,
        dir_path: str,
        save: bool = False,
        save_dir: str = "./runs/inference",
    ) -> List[ImageResult]:
        """批量文件夹推理"""
        dir_path = Path(dir_path)
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

        results = []
        for img_path in sorted(dir_path.iterdir()):
            if img_path.suffix.lower() in image_exts:
                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = self._detect_single(image, save, save_dir, img_path=str(img_path))
                results.append(result)

        return results

    def _save_annotated_image(
        self,
        image: np.ndarray,
        detections: List[DetectionResult],
        save_dir: str,
        img_path: str,
    ):
        """保存带标注框的图像"""
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        # BGR格式
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        colors = [
            (0, 255, 0),     # Center - Green
            (255, 0, 0),     # Donut - Blue
            (0, 0, 255),     # Edge-Loc - Red
            (255, 255, 0),   # Edge-Ring - Cyan
            (255, 0, 255),   # Loc - Magenta
            (0, 255, 255),   # Scratch - Yellow
            (128, 128, 0),   # Random - Teal
            (128, 0, 128),   # Near-full - Purple
        ]

        for det in detections:
            color = colors[det.class_id % len(colors)]
            x1, y1, x2, y2 = map(int, det.bbox)

            # 画框
            cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)

            # 标签
            label = f"{det.class_name}: {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image_bgr, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(image_bgr, label, (x1 + 2, y1 - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 保存
        img_name = Path(img_path).stem
        save_path = Path(save_dir) / f"{img_name}_detected.jpg"
        cv2.imwrite(str(save_path), image_bgr)

    def get_statistics(self, results: List[ImageResult]) -> Dict:
        """汇总批量推理统计"""
        total_defects = 0
        defect_counts = {name: 0 for name in self.CLASS_NAMES}
        total_time = 0.0

        for r in results:
            total_defects += r.num_defects
            total_time += r.inference_time
            for det in r.detections:
                if det.class_name in defect_counts:
                    defect_counts[det.class_name] += 1

        return {
            "total_images": len(results),
            "total_defects": total_defects,
            "avg_defects_per_image": total_defects / max(len(results), 1),
            "defect_distribution": defect_counts,
            "total_inference_time": round(total_time, 3),
            "avg_inference_time_ms": round(total_time / max(len(results), 1) * 1000, 2),
        }


def batch_inference(
    model_path: str,
    source_dir: str,
    conf_thres: float = 0.25,
    save_dir: str = "./runs/inference",
) -> List[ImageResult]:
    """批量推理便捷函数"""
    detector = WaferDefectDetector(
        model_path=model_path,
        conf_thres=conf_thres,
    )
    return detector.detect(source=source_dir, save=True, save_dir=save_dir)
