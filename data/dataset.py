"""
WM-811K 晶圆缺陷数据集加载器
=============================
支持从原始WM-811K数据集加载晶圆图(Wafer Bin Map),
将晶圆图转换为YOLO检测格式(图像 + bbox标签)。
"""

import os
import pickle
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import random_split
import yaml

from .preprocess import WaferPreprocessor


class WMDataset(Dataset):
    """WM-811K 晶圆缺陷检测数据集

    将原始晶圆Bin Map转换为YOLO检测格式:
    - 生成晶圆可视化图像 (3通道)
    - 通过缺陷区域分析生成伪边界框
    - 提供YOLO格式标签 (class_id cx cy w h, 归一化)

    缺陷类别映射:
        0: Center, 1: Donut, 2: Edge-Loc, 3: Edge-Ring,
        4: Loc, 5: Scratch, 6: Random, 7: Near-full
    """

    CLASS_NAMES = [
        "Center", "Donut", "Edge-Loc", "Edge-Ring",
        "Loc", "Scratch", "Random", "Near-full"
    ]
    CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

    def __init__(
        self,
        data_root: str,
        wafer_size: Tuple[int, int] = (96, 96),
        split: str = "train",
        split_ratio: Tuple[float, float, float] = (0.70, 0.15, 0.15),
        transform: Optional[Callable] = None,
        min_defect_area: int = 8,
        cache_images: bool = True,
        seed: int = 42,
    ):
        """
        Args:
            data_root: WM-811K数据集根目录
            wafer_size: 统一resize尺寸 (H, W)
            split: 'train' | 'val' | 'test'
            split_ratio: 数据集划分比例
            transform: 数据增强变换
            min_defect_area: 最小缺陷面积阈值
            cache_images: 是否缓存处理后图像到内存
            seed: 随机种子
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.wafer_size = wafer_size
        self.split = split
        self.transform = transform
        self.min_defect_area = min_defect_area
        self.cache_images = cache_images
        self.seed = seed

        self.preprocessor = WaferPreprocessor(
            target_size=wafer_size,
            min_defect_area=min_defect_area,
        )

        # 加载数据
        self.samples = self._load_dataset()

        # 划分数据集
        self.samples = self._split_dataset(self.samples, split_ratio)

        # 预处理所有样本并缓存
        self._cache = {}
        if cache_images:
            print(f"[{split}] 预处理并缓存 {len(self.samples)} 个样本...")
            self._preprocess_all()

    def _load_dataset(self) -> List[Dict]:
        """从WM-811K数据文件加载样本"""
        samples = []

        # 尝试多种可能的文件格式
        pkl_path = self.data_root / "WM811K.pkl"
        npy_dir = self.data_root / "wafer_maps"

        if pkl_path.exists():
            samples = self._load_from_pickle(pkl_path)
        elif npy_dir.exists():
            samples = self._load_from_directory(npy_dir)
        else:
            # 生成模拟数据用于演示/开发环境
            print(f"[警告] 未找到WM-811K数据文件，使用模拟数据")
            samples = self._generate_demo_data()

        return samples

    def _load_from_pickle(self, pkl_path: Path) -> List[Dict]:
        """从pickle文件加载数据集"""
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        samples = []
        for wafer_id, info in data.items():
            wafer_map = info.get("waferMap")
            failure_type = info.get("failureType")
            if wafer_map is not None and failure_type is not None:
                # 处理多维标签
                if isinstance(failure_type, (list, np.ndarray)):
                    failure_type = str(failure_type[0]) if len(failure_type) > 0 else "none"
                failure_type = str(failure_type).strip()

                # 过滤无缺陷样本（可选）
                if failure_type.lower() in ["none", "null", "", "nan"]:
                    continue

                # 标准化缺陷类型名称
                failure_type = self._normalize_label(failure_type)
                if failure_type in self.CLASS_TO_IDX:
                    samples.append({
                        "id": str(wafer_id),
                        "wafer_map": np.array(wafer_map, dtype=np.float32),
                        "label": failure_type,
                        "class_id": self.CLASS_TO_IDX[failure_type],
                    })

        print(f"从 {pkl_path} 加载了 {len(samples)} 个有效样本")
        return samples

    def _load_from_directory(self, npy_dir: Path) -> List[Dict]:
        """从numpy文件目录加载数据集"""
        samples = []
        label_file = npy_dir / "labels.csv"

        labels_map = {}
        if label_file.exists():
            import pandas as pd
            df = pd.read_csv(label_file)
            for _, row in df.iterrows():
                labels_map[str(row["id"])] = str(row["label"])

        for npy_file in sorted(npy_dir.glob("*.npy")):
            wafer_map = np.load(npy_file)
            wafer_id = npy_file.stem
            label = labels_map.get(wafer_id, "unknown")
            label = self._normalize_label(label)

            if label in self.CLASS_TO_IDX:
                samples.append({
                    "id": wafer_id,
                    "wafer_map": wafer_map.astype(np.float32),
                    "label": label,
                    "class_id": self.CLASS_TO_IDX[label],
                })

        print(f"从 {npy_dir} 加载了 {len(samples)} 个有效样本")
        return samples

    def _normalize_label(self, label: str) -> str:
        """标准化缺陷类型标签名称"""
        label = label.strip()
        # WM-811K 中的标签映射
        label_map = {
            "center": "Center",
            "donut": "Donut",
            "edge-loc": "Edge-Loc",
            "edgeloc": "Edge-Loc",
            "edge_loc": "Edge-Loc",
            "edge-ring": "Edge-Ring",
            "edgering": "Edge-Ring",
            "edge_ring": "Edge-Ring",
            "loc": "Loc",
            "scratch": "Scratch",
            "random": "Random",
            "near-full": "Near-full",
            "nearfull": "Near-full",
            "near_full": "Near-full",
        }
        return label_map.get(label.lower(), label)

    def _generate_demo_data(self) -> List[Dict]:
        """生成模拟晶圆缺陷数据用于演示"""
        np.random.seed(self.seed)
        samples = []
        h, w = 96, 96

        defect_patterns = {
            "Center": lambda: self._gen_center_defect(h, w),
            "Donut": lambda: self._gen_donut_defect(h, w),
            "Edge-Loc": lambda: self._gen_edge_loc_defect(h, w),
            "Edge-Ring": lambda: self._gen_edge_ring_defect(h, w),
            "Loc": lambda: self._gen_loc_defect(h, w),
            "Scratch": lambda: self._gen_scratch_defect(h, w),
            "Random": lambda: self._gen_random_defect(h, w),
            "Near-full": lambda: self._gen_near_full_defect(h, w),
        }

        for label_name in self.CLASS_NAMES:
            for i in range(200):
                wafer_map = defect_patterns[label_name]()
                samples.append({
                    "id": f"demo_{label_name}_{i:04d}",
                    "wafer_map": wafer_map.astype(np.float32),
                    "label": label_name,
                    "class_id": self.CLASS_TO_IDX[label_name],
                })

        print(f"生成了 {len(samples)} 个模拟样本")
        return samples

    # --- 缺陷模式生成器 (模拟数据) ---
    def _gen_center_defect(self, h, w):
        """中心缺陷：晶圆中心区域出问题"""
        img = np.ones((h, w), dtype=np.float32)
        cy, cx = h // 2, w // 2
        rr, cc = np.ogrid[:h, :w]
        mask = ((rr - cy)**2 + (cc - cx)**2) < (min(h, w) * 0.15)**2
        noise = np.random.rand(h, w) * 0.3
        img[mask] = noise[mask]
        return img

    def _gen_donut_defect(self, h, w):
        """环状缺陷：环形区域异常"""
        img = np.ones((h, w), dtype=np.float32)
        cy, cx = h // 2, w // 2
        rr, cc = np.ogrid[:h, :w]
        dist = np.sqrt((rr - cy)**2 + (cc - cx)**2)
        r1, r2 = min(h, w) * 0.2, min(h, w) * 0.35
        mask = (dist > r1) & (dist < r2)
        noise = np.random.rand(h, w) * 0.35
        img[mask] = noise[mask]
        return img

    def _gen_edge_loc_defect(self, h, w):
        """边缘局部缺陷"""
        img = np.ones((h, w), dtype=np.float32)
        edge_pos = np.random.choice(["top", "bottom", "left", "right"])
        size = np.random.randint(10, 30)
        x0 = np.random.randint(0, w - size)
        y0 = np.random.randint(0, h - size)

        if edge_pos == "top":
            y0 = 0
        elif edge_pos == "bottom":
            y0 = h - size
        elif edge_pos == "left":
            x0 = 0
        else:
            x0 = w - size

        noise = np.random.rand(size, size) * 0.4
        img[y0:y0+size, x0:x0+size] = noise
        return img

    def _gen_edge_ring_defect(self, h, w):
        """边缘环状缺陷"""
        img = np.ones((h, w), dtype=np.float32)
        cy, cx = h // 2, w // 2
        rr, cc = np.ogrid[:h, :w]
        dist = np.sqrt((rr - cy)**2 + (cc - cx)**2)
        r = min(h, w) * 0.4
        mask = dist > r
        noise = np.random.rand(h, w) * 0.35
        img[mask] = noise[mask]
        return img

    def _gen_loc_defect(self, h, w):
        """局部点缺陷"""
        img = np.ones((h, w), dtype=np.float32)
        n_clusters = np.random.randint(1, 5)
        for _ in range(n_clusters):
            cy = np.random.randint(h // 6, 5 * h // 6)
            cx = np.random.randint(w // 6, 5 * w // 6)
            rr, cc = np.ogrid[:h, :w]
            mask = ((rr - cy)**2 + (cc - cx)**2) < (min(h, w) * 0.04)**2
            noise = np.random.rand(h, w) * 0.5
            img[mask] = noise[mask]
        return img

    def _gen_scratch_defect(self, h, w):
        """划痕缺陷：线状异常"""
        img = np.ones((h, w), dtype=np.float32)
        n_scratches = np.random.randint(1, 4)
        for _ in range(n_scratches):
            x1, y1 = np.random.randint(0, w), np.random.randint(0, h)
            length = np.random.randint(20, 60)
            angle = np.random.uniform(0, 2 * np.pi)
            thickness = np.random.randint(2, 6)
            x2 = int(x1 + length * np.cos(angle))
            y2 = int(y1 + length * np.sin(angle))
            x2 = np.clip(x2, 0, w - 1)
            y2 = np.clip(y2, 0, h - 1)
            cv2.line(img, (x1, y1), (x2, y2), 0.2, thickness)
        return img

    def _gen_random_defect(self, h, w):
        """随机散布缺陷"""
        img = np.ones((h, w), dtype=np.float32)
        n = np.random.randint(15, 60)
        for _ in range(n):
            cy = np.random.randint(0, h)
            cx = np.random.randint(0, w)
            r = np.random.randint(1, 5)
            rr, cc = np.ogrid[:h, :w]
            mask = ((rr - cy)**2 + (cc - cx)**2) < r**2
            img[mask] = np.random.rand() * 0.5
        return img

    def _gen_near_full_defect(self, h, w):
        """大面积缺陷"""
        img = np.ones((h, w), dtype=np.float32)
        mask = np.random.rand(h, w) > 0.3
        noise = np.random.rand(h, w) * 0.5
        img[mask] = noise[mask]
        return img

    def _split_dataset(
        self,
        samples: List[Dict],
        split_ratio: Tuple[float, float, float],
    ) -> List[Dict]:
        """按比例划分数据集"""
        n = len(samples)
        indices = list(range(n))
        np.random.seed(self.seed)
        np.random.shuffle(indices)

        train_end = int(n * split_ratio[0])
        val_end = train_end + int(n * split_ratio[1])

        if self.split == "train":
            selected = indices[:train_end]
        elif self.split == "val":
            selected = indices[train_end:val_end]
        else:
            selected = indices[val_end:]

        return [samples[i] for i in selected]

    def _preprocess_all(self):
        """预处理并缓存所有样本"""
        for idx, sample in enumerate(self.samples):
            img, labels = self.preprocessor.process(sample["wafer_map"], sample["class_id"])
            self._cache[idx] = (img, labels)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            img: (3, H, W) tensor, 归一化到[0,1]
            labels: (N, 5) tensor [class_id, cx, cy, w, h] 归一化坐标
        """
        if self.cache_images and idx in self._cache:
            img, labels = self._cache[idx]
        else:
            sample = self.samples[idx]
            img, labels = self.preprocessor.process(sample["wafer_map"], sample["class_id"])

        # 转换成tensor
        img_tensor = torch.from_numpy(img).float().permute(2, 0, 1)  # (H,W,C) -> (C,H,W)

        if len(labels) > 0:
            labels_tensor = torch.from_numpy(np.array(labels, dtype=np.float32))
        else:
            labels_tensor = torch.zeros((0, 5), dtype=torch.float32)

        # 数据增强 (仅训练时)
        if self.transform is not None:
            img_np = img_tensor.permute(1, 2, 0).numpy()  # (C,H,W) -> (H,W,C)
            augmented = self.transform(image=img_np, bboxes=labels[:, 1:] if len(labels) > 0 else [],
                                        class_labels=labels[:, 0].astype(int) if len(labels) > 0 else [])
            img_np = augmented["image"]
            img_tensor = torch.from_numpy(img_np).float().permute(2, 0, 1)

            if len(augmented["bboxes"]) > 0:
                bboxes = np.array(augmented["bboxes"])
                class_labels = np.array(augmented["class_labels"]).reshape(-1, 1)
                labels_tensor = torch.from_numpy(
                    np.concatenate([class_labels, bboxes], axis=1)
                ).float()
            else:
                labels_tensor = torch.zeros((0, 5), dtype=torch.float32)

        return img_tensor, labels_tensor

    def get_sample_info(self, idx: int) -> Dict:
        """获取样本元信息（调试用）"""
        sample = self.samples[idx]
        return {"id": sample["id"], "label": sample["label"], "class_id": sample["class_id"]}


def collate_fn(batch):
    """自定义collate，处理不同数量的bbox"""
    images = []
    labels = []
    for img, lbl in batch:
        images.append(img)
        if len(lbl) > 0:
            # 添加batch index
            batch_idx = torch.full((lbl.shape[0], 1), len(labels))
            labels.append(torch.cat([batch_idx, lbl], dim=1))
        else:
            labels.append(torch.zeros((0, 6), dtype=torch.float32))

    images = torch.stack(images, dim=0)
    if len(labels) > 0 and all(len(l) > 0 for l in labels):
        labels = torch.cat(labels, dim=0)
    elif any(len(l) > 0 for l in labels):
        labels = torch.cat([l for l in labels if len(l) > 0], dim=0)
    else:
        labels = torch.zeros((0, 6), dtype=torch.float32)

    return images, labels


def create_dataloaders(
    data_root: str,
    wafer_size: Tuple[int, int] = (96, 96),
    batch_size: int = 16,
    workers: int = 4,
    split_ratio: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    transform_train: Optional[Callable] = None,
    transform_val: Optional[Callable] = None,
    cache_images: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """创建训练/验证/测试 DataLoader

    Returns:
        train_loader, val_loader, test_loader
    """
    # 创建数据集
    train_dataset = WMDataset(
        data_root=data_root,
        wafer_size=wafer_size,
        split="train",
        split_ratio=split_ratio,
        transform=transform_train,
        cache_images=cache_images,
        seed=seed,
    )

    val_dataset = WMDataset(
        data_root=data_root,
        wafer_size=wafer_size,
        split="val",
        split_ratio=split_ratio,
        transform=transform_val,
        cache_images=cache_images,
        seed=seed,
    )

    test_dataset = WMDataset(
        data_root=data_root,
        wafer_size=wafer_size,
        split="test",
        split_ratio=split_ratio,
        transform=transform_val,
        cache_images=cache_images,
        seed=seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    print(f"数据集统计:")
    print(f"  训练集: {len(train_dataset)} 样本, {len(train_loader)} batches")
    print(f"  验证集: {len(val_dataset)} 样本, {len(val_loader)} batches")
    print(f"  测试集: {len(test_dataset)} 样本, {len(test_loader)} batches")

    return train_loader, val_loader, test_loader
