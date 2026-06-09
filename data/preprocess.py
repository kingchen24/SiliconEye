"""
晶圆图预处理模块
===============
将WM-811K原始晶圆Bin Map转换为:
1. 3通道可视化图像（便于YOLO训练）
2. YOLO格式边界框标签
"""

import cv2
import numpy as np
from typing import List, Tuple


class WaferPreprocessor:
    """晶圆图预处理器

    将2D晶圆Bin Map转换为适合YOLO检测的图像和标签格式。
    通过连通域分析自动生成缺陷区域的边界框。
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (96, 96),
        min_defect_area: int = 8,
        colorize: bool = True,
    ):
        """
        Args:
            target_size: 输出图像尺寸 (H, W)
            min_defect_area: 最小缺陷面积 (像素), 过滤噪声
            colorize: 是否生成彩色可视化图像
        """
        self.target_size = target_size
        self.min_defect_area = min_defect_area
        self.colorize = colorize

        # 定义颜色映射 (BGR格式)
        self.color_map = {
            0: (56, 56, 255),     # 缺陷区域 - 红色
            1: (0, 0, 0),         # 背景 - 黑色
            2: (255, 255, 255),   # 无die区域 - 白色
        }

    def process(
        self,
        wafer_map: np.ndarray,
        class_id: int,
    ) -> Tuple[np.ndarray, List[List[float]]]:
        """
        处理单个晶圆图

        Args:
            wafer_map: 原始2D晶圆bin map, shape (H, W)
            class_id: 缺陷类别ID

        Returns:
            image: (H, W, 3) uint8图像, 归一化到[0, 255]
            labels: List of [class_id, cx, cy, w, h], 坐标归一化到[0,1]
        """
        # Step 1: 归一化 & resize
        wafer_map = self._normalize_wafer(wafer_map)
        h, w = wafer_map.shape

        # Step 2: 生成3通道图像
        image = self._to_image(wafer_map)

        # Step 3: 生成边界框
        labels = self._generate_bboxes(wafer_map, class_id, h, w)

        return image, labels

    def _normalize_wafer(self, wafer_map: np.ndarray) -> np.ndarray:
        """归一化晶圆图到目标尺寸"""
        wafer_map = wafer_map.astype(np.float32)

        # 处理NaN和Inf
        wafer_map = np.nan_to_num(wafer_map, nan=0.0, posinf=1.0, neginf=0.0)

        # 归一化到[0, 1]
        min_val, max_val = wafer_map.min(), wafer_map.max()
        if max_val - min_val > 1e-8:
            wafer_map = (wafer_map - min_val) / (max_val - min_val)
        else:
            wafer_map = np.zeros_like(wafer_map)

        # Resize
        if wafer_map.shape != self.target_size:
            wafer_map = cv2.resize(
                wafer_map,
                (self.target_size[1], self.target_size[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        return wafer_map

    def _to_image(self, wafer_map: np.ndarray) -> np.ndarray:
        """将晶圆图转换为3通道可视化图像"""
        if self.colorize:
            # 生成彩色图像: 缺陷区域用暖色, 正常区域用冷色
            # 使用colormap映射
            colored = cv2.applyColorMap(
                (wafer_map * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )
            image = cv2.resize(colored, (640, 640), interpolation=cv2.INTER_LINEAR)
        else:
            # 转换为3通道灰度
            gray = (wafer_map * 255).astype(np.uint8)
            gray = cv2.resize(gray, (640, 640), interpolation=cv2.INTER_LINEAR)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        return image

    def _generate_bboxes(
        self,
        wafer_map: np.ndarray,
        class_id: int,
        h_orig: int,
        w_orig: int,
    ) -> List[List[float]]:
        """从晶圆图生成缺陷边界框

        使用多阈值二值化 + 连通域分析来检测缺陷区域,
        并将坐标映射到640x640的YOLO输入空间。

        Args:
            wafer_map: 归一化晶圆图 (target_size)
            class_id: 缺陷类别ID
            h_orig: 原始高度
            w_orig: 原始宽度

        Returns:
            labels: List of [class_id, cx, cy, w, h] in [0,1]
        """
        h_out, w_out = 640, 640
        labels = []

        # 多阈值策略：检测不同严重程度的缺陷
        thresholds = [0.2, 0.4, 0.6, 0.8]

        for _, thresh in enumerate(thresholds):
            # 二值化：值越低越可能是缺陷
            binary = (wafer_map < thresh).astype(np.uint8) * 255

            # 形态学操作去噪
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            # 连通域分析
            num_labels, labels_map, stats, centroids = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )

            for i in range(1, num_labels):  # 跳过背景 (label 0)
                area = stats[i, cv2.CC_STAT_AREA]
                if area < self.min_defect_area:
                    continue

                x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
                               stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]

                # 映射坐标到640x640
                x_scaled = x * w_out / w_orig
                y_scaled = y * h_out / h_orig
                w_scaled = bw * w_out / w_orig
                h_scaled = bh * h_out / h_orig

                # 转换为YOLO格式: [cx, cy, w, h] 归一化
                cx = (x_scaled + w_scaled / 2) / w_out
                cy = (y_scaled + h_scaled / 2) / h_out
                bw_norm = w_scaled / w_out
                bh_norm = h_scaled / h_out

                # 确保在有效范围内
                cx = np.clip(cx, 0.0, 1.0)
                cy = np.clip(cy, 0.0, 1.0)
                bw_norm = np.clip(bw_norm, 0.0, 1.0)
                bh_norm = np.clip(bh_norm, 0.0, 1.0)

                labels.append([float(class_id), float(cx), float(cy), float(bw_norm), float(bh_norm)])

        # 如果没有检测到足够bbox, 使用全局bbox作为fallback
        if len(labels) == 0:
            # 使用整个晶圆作为默认bbox
            labels.append([float(class_id), 0.5, 0.5, 0.9, 0.9])

        # NMS去重合并重叠bbox
        labels = self._bbox_nms(labels)

        return labels

    def _bbox_nms(self, labels: List[List[float]], iou_thresh: float = 0.5) -> List[List[float]]:
        """对bbox进行NMS去重"""
        if len(labels) <= 1:
            return labels

        labels = np.array(labels)
        keep = []

        # 按面积排序 (大bbox优先)
        areas = labels[:, 3] * labels[:, 4]
        order = areas.argsort()[::-1]

        while len(order) > 0:
            i = order[0]
            keep.append(i)

            if len(order) == 1:
                break

            # 计算IoU
            xx1 = np.maximum(labels[i, 1] - labels[i, 3] / 2,
                             labels[order[1:], 1] - labels[order[1:], 3] / 2)
            yy1 = np.maximum(labels[i, 2] - labels[i, 4] / 2,
                             labels[order[1:], 2] - labels[order[1:], 4] / 2)
            xx2 = np.minimum(labels[i, 1] + labels[i, 3] / 2,
                             labels[order[1:], 1] + labels[order[1:], 3] / 2)
            yy2 = np.minimum(labels[i, 2] + labels[i, 4] / 2,
                             labels[order[1:], 2] + labels[order[1:], 4] / 2)

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)

            order = order[1:][iou < iou_thresh]

        return labels[keep].tolist()
