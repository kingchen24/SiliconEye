"""
数据增强流水线
============
基于Albumentations构建晶圆缺陷检测专用数据增强策略。
支持空间变换、颜色增强、混合增强(Mosaic/MixUp)等。
"""

import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Dict, Any


def get_augmentation_pipeline(
    img_size: int = 640,
    stage: str = "train",
    aug_config: Dict[str, Any] = None,
) -> A.Compose:
    """获取数据增强流水线

    Args:
        img_size: 图像尺寸
        stage: 'train' | 'val' | 'test'
        aug_config: 增强参数配置字典

    Returns:
        Albumentations Compose 对象
    """
    if stage in ("val", "test"):
        # 验证/测试: 仅resize
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
        ], bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.3,
        ))

    cfg = aug_config or {}
    transforms = []

    # ---- 空间变换 ----
    spatial_transforms = [
        A.RandomResizedCrop(
            height=img_size, width=img_size,
            scale=(0.8, 1.0),
            p=0.3,
        ),
        A.Rotate(
            limit=cfg.get("degrees", 10),
            border_mode=0,  # cv2.BORDER_CONSTANT
            p=0.5,
        ),
        A.HorizontalFlip(p=cfg.get("fliplr", 0.5)),
        A.VerticalFlip(p=cfg.get("flipud", 0.5)),
        A.ShiftScaleRotate(
            shift_limit=cfg.get("translate", 0.1),
            scale_limit=cfg.get("scale", 0.3),
            rotate_limit=0,
            border_mode=0,
            p=0.5,
        ),
        A.Affine(
            shear=cfg.get("shear", 2.0),
            mode=0,
            p=0.3,
        ),
    ]
    transforms.extend(spatial_transforms)

    # ---- 像素级增强 ----
    pixel_transforms = [
        A.HueSaturationValue(
            hue_shift_limit=int(cfg.get("hsv_h", 0.015) * 180),
            sat_shift_limit=int(cfg.get("hsv_s", 0.7) * 255),
            val_shift_limit=int(cfg.get("hsv_v", 0.4) * 255),
            p=0.5,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5,
        ),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.Blur(blur_limit=3, p=0.2),
    ]
    transforms.extend(pixel_transforms)

    # ---- 归一化 ----
    transforms.append(
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])
    )

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.3,
        ),
    )


class MosaicAugmentation:
    """Mosaic 数据增强

    将4张图像拼接为一张，丰富小目标检测能力。
    适合晶圆缺陷中局部小缺陷的检测。
    """

    def __init__(self, img_size: int = 640, p: float = 0.5):
        self.img_size = img_size
        self.p = p

    def __call__(self, images, labels_list):
        """应用Mosaic增强到batch

        Args:
            images: List of (C,H,W) tensors
            labels_list: List of (N,5) tensors

        Returns:
            merged_image, merged_labels
        """
        if len(images) < 4:
            return images[0], labels_list[0]

        import torch

        s = self.img_size
        # 随机中心点
        yc, xc = int(np.random.uniform(s // 4, 3 * s // 4)), \
                 int(np.random.uniform(s // 4, 3 * s // 4))

        result_image = torch.zeros((3, s, s))
        result_labels = []

        # 4个象限索引
        indices = list(range(len(images)))
        np.random.shuffle(indices)
        indices = indices[:4]

        # 每个象限放置一张图
        placements = [
            (0, 0, xc, yc),           # 左上
            (xc, 0, s - xc, yc),      # 右上
            (0, yc, xc, s - yc),      # 左下
            (xc, yc, s - xc, s - yc), # 右下
        ]

        for (px, py, pw, ph), idx in zip(placements, indices):
            img = images[idx].clone()
            labels = labels_list[idx].clone()

            # Resize图像到对应象限大小
            if img.shape[1:] != (ph, pw):
                img = torch.nn.functional.interpolate(
                    img.unsqueeze(0), size=(ph, pw), mode="bilinear", align_corners=False
                ).squeeze(0)

            result_image[:, py:py+ph, px:px+pw] = img

            # 调整labels坐标
            if len(labels) > 0:
                labels[:, 1] = (labels[:, 1] * pw + px) / s  # cx
                labels[:, 2] = (labels[:, 2] * ph + py) / s  # cy
                labels[:, 3] = labels[:, 3] * pw / s          # w
                labels[:, 4] = labels[:, 4] * ph / s          # h
                result_labels.append(labels)

        if result_labels:
            merged_labels = torch.cat(result_labels, dim=0)
        else:
            merged_labels = torch.zeros((0, 5))

        return result_image, merged_labels


def _apply_mosaic_batch(images, targets, mosaic, p=0.5):
    """对batch内的样本应用Mosaic (YOLO风格)"""
    import numpy as np
    if np.random.random() > p:
        return images, targets
    # Mosaic实现细节由collate_fn处理
    return images, targets
