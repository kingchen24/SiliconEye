"""
评估指标计算模块
===============
计算目标检测标准指标: Precision, Recall, mAP, AP@50, AP@75等。
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    计算两个边界框的IoU

    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]

    Returns:
        IoU值
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area


def compute_ap(
    recall: np.ndarray,
    precision: np.ndarray,
    method: str = "interpolated",
) -> float:
    """
    计算Average Precision

    Args:
        recall: 召回率数组 (已排序)
        precision: 精度数组
        method: 'interpolated' (11-point) 或 'continuous'

    Returns:
        AP值
    """
    if len(recall) == 0:
        return 0.0

    if method == "interpolated":
        # 11-point interpolated AP
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11.0
        return ap

    else:
        # Continuous AP (AUC)
        # 添加起点和终点
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([0.0], precision, [0.0]))

        # 使precision单调递减
        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])

        # 计算AUC
        indices = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1])
        return float(ap)


class MetricsCalculator:
    """目标检测指标计算器

    计算Precision, Recall, mAP, F1-Score等标准指标。
    支持逐类别分析和混淆矩阵构建。
    """

    IOU_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    def __init__(self, num_classes: int = 8, class_names: List[str] = None):
        """
        Args:
            num_classes: 类别数
            class_names: 类别名称列表
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]

        # 累积存储
        self.reset()

    def reset(self):
        """重置累积统计"""
        self.all_predictions: List[Dict] = []
        self.all_targets: List[Dict] = []
        self.confusion = np.zeros((self.num_classes, self.num_classes))

    def update(
        self,
        predictions: List[Dict],
        targets: List[Dict],
        image_id: str = "",
    ):
        """更新一批预测和标签

        Args:
            predictions: 预测列表 [{bbox, confidence, class_id}, ...]
            targets: 标签列表 [{bbox, class_id}, ...]
            image_id: 图像ID
        """
        for pred in predictions:
            pred["image_id"] = image_id
            self.all_predictions.append(pred)

        for tgt in targets:
            tgt["image_id"] = image_id
            self.all_targets.append(tgt)

    def compute(self, iou_thresh: float = 0.5) -> Dict[str, float]:
        """
        计算所有指标

        Args:
            iou_thresh: IoU阈值

        Returns:
            metrics: 包含所有指标的字典
        """
        metrics = {}

        # 按类别分组
        pred_by_class = defaultdict(list)
        tgt_by_class = defaultdict(list)

        for pred in self.all_predictions:
            pred_by_class[pred["class_id"]].append(pred)

        for tgt in self.all_targets:
            tgt_by_class[tgt["class_id"]].append(tgt)

        # 计算每个类别的AP
        aps = []
        precisions = []
        recalls = []

        for cls_id in range(self.num_classes):
            cls_preds = pred_by_class.get(cls_id, [])
            cls_tgts = tgt_by_class.get(cls_id, [])

            if len(cls_tgts) == 0:
                ap = 0.0 if len(cls_preds) == 0 else np.nan
                aps.append(ap)
                continue

            # 按置信度排序
            cls_preds = sorted(cls_preds, key=lambda x: x["confidence"], reverse=True)

            # 匹配
            tp = np.zeros(len(cls_preds))
            fp = np.zeros(len(cls_preds))
            matched = [False] * len(cls_tgts)

            for i, pred in enumerate(cls_preds):
                best_iou = 0.0
                best_idx = -1

                for j, tgt in enumerate(cls_tgts):
                    if matched[j]:
                        continue
                    iou = compute_iou(pred["bbox"], tgt["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = j

                if best_iou >= iou_thresh and best_idx >= 0:
                    tp[i] = 1.0
                    matched[best_idx] = True
                else:
                    fp[i] = 1.0

            # 累积TP/FP
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)

            recall_cls = tp_cumsum / max(len(cls_tgts), 1)
            precision_cls = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-8)

            ap = compute_ap(recall_cls, precision_cls, method="continuous")
            aps.append(ap if not np.isnan(ap) else 0.0)

            if len(precision_cls) > 0:
                precisions.append(precision_cls[-1])
            if len(recall_cls) > 0:
                recalls.append(recall_cls[-1])

        # 汇总指标
        valid_aps = [ap for ap in aps if not np.isnan(ap)]
        metrics["mAP"] = np.mean(valid_aps) if valid_aps else 0.0
        metrics["AP50"] = metrics["mAP"]  # 与mAP@50相同

        metrics["precision"] = np.mean(precisions) if precisions else 0.0
        metrics["recall"] = np.mean(recalls) if recalls else 0.0

        if metrics["precision"] + metrics["recall"] > 0:
            metrics["f1_score"] = 2 * metrics["precision"] * metrics["recall"] / \
                                  (metrics["precision"] + metrics["recall"])
        else:
            metrics["f1_score"] = 0.0

        # 逐类别指标
        for cls_id in range(self.num_classes):
            metrics[f"AP_{self.class_names[cls_id]}"] = aps[cls_id] if cls_id < len(aps) else 0.0

        return metrics

    def compute_confusion_matrix(self, iou_thresh: float = 0.5) -> np.ndarray:
        """基于检测结果构建混淆矩阵"""
        cm = np.zeros((self.num_classes, self.num_classes))

        # 按图像ID分组
        pred_by_image = defaultdict(list)
        for pred in self.all_predictions:
            if pred.get("confidence", 0) >= 0.25:
                pred_by_image[pred.get("image_id", "")].append(pred)

        for tgt in self.all_targets:
            img_id = tgt.get("image_id", "")
            true_cls = tgt.get("class_id", 0)
            best_conf = 0.0
            best_cls = true_cls

            # 查找匹配的预测
            for pred in pred_by_image.get(img_id, []):
                iou = compute_iou(pred["bbox"], tgt["bbox"])
                if iou >= iou_thresh and pred["confidence"] > best_conf:
                    best_conf = pred["confidence"]
                    best_cls = pred["class_id"]

            cm[true_cls, best_cls] += 1

        self.confusion = cm
        return cm


def compute_metrics(
    predictions: List[Dict],
    targets: List[Dict],
    num_classes: int = 8,
    class_names: List[str] = None,
    iou_thresh: float = 0.5,
) -> Dict:
    """便捷函数：一键计算所有指标

    Args:
        predictions: 预测列表
        targets: 标签列表
        num_classes: 类别数
        class_names: 类别名称
        iou_thresh: IoU阈值

    Returns:
        指标字典
    """
    calculator = MetricsCalculator(num_classes=num_classes, class_names=class_names)
    for pred, tgt in zip(predictions, targets):
        calculator.update([pred], [tgt] if isinstance(tgt, dict) else tgt)
    return calculator.compute(iou_thresh=iou_thresh)
