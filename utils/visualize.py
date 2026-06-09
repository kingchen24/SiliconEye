"""
可视化分析模块
=============
提供训练曲线、混淆矩阵、检测结果、缺陷分布等多维度可视化。
支持中文显示。
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties
import seaborn as sns

# 尝试设置中文字体
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

# Seaborn样式
sns.set_style("whitegrid")
sns.set_palette("husl")


class Visualizer:
    """晶圆缺陷检测可视化器

    生成以下可视化报告:
    1. 训练过程曲线 (Loss, mAP, Precision, Recall)
    2. 混淆矩阵
    3. 缺陷类别分布
    4. 检测结果可视化
    5. 晶圆图缺陷热力图
    6. 综合评估报告
    """

    CLASS_NAMES = [
        "Center", "Donut", "Edge-Loc", "Edge-Ring",
        "Loc", "Scratch", "Random", "Near-full"
    ]

    CLASS_COLORS = [
        "#2ecc71", "#e74c3c", "#3498db", "#f39c12",
        "#9b59b6", "#f1c40f", "#1abc9c", "#e67e22"
    ]

    def __init__(self, output_dir: str = "./runs/visualization"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figsize_base = (12, 8)

    def plot_training_curves(
        self,
        history: Dict[str, List[float]],
        title: str = "晶圆缺陷检测 - 训练曲线",
        save: bool = True,
    ) -> plt.Figure:
        """
        绘制训练Loss和指标曲线

        Args:
            history: 训练历史字典, 包含各指标按epoch的值
            title: 图表标题
            save: 是否保存

        Returns:
            matplotlib Figure
        """
        n_metrics = len(history)
        if n_metrics == 0:
            print("[可视化] 无训练历史数据")
            return None

        cols = min(2, n_metrics)
        rows = (n_metrics + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows))
        if rows * cols == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, (name, values) in enumerate(history.items()):
            ax = axes[idx]
            epochs = range(1, len(values) + 1)
            ax.plot(epochs, values, "b-", linewidth=1.5, alpha=0.8, label=name)

            # 标注最佳值
            if values:
                best_val = max(values) if "loss" not in name.lower() else min(values)
                best_epoch = values.index(best_val) + 1
                ax.axvline(x=best_epoch, color="red", linestyle="--", alpha=0.3)
                ax.scatter([best_epoch], [best_val], color="red", s=50, zorder=5)
                ax.annotate(f"Best: {best_val:.4f}",
                           xy=(best_epoch, best_val),
                           xytext=(10, 10), textcoords="offset points",
                           fontsize=9, color="red")

            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel(name, fontsize=11)
            ax.set_title(f"{name} over Training", fontsize=12)
            ax.legend(loc="best", fontsize=9)
            ax.grid(True, alpha=0.3)

        # 隐藏多余的子图
        for idx in range(n_metrics, len(axes)):
            axes[idx].set_visible(False)

        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()

        if save:
            save_path = self.output_dir / "training_curves.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[可视化] 训练曲线已保存: {save_path}")

        return fig

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str] = None,
        normalize: bool = True,
        title: str = "缺陷分类 - 混淆矩阵",
        save: bool = True,
    ) -> plt.Figure:
        """
        绘制混淆矩阵

        Args:
            cm: 混淆矩阵 (N x N)
            class_names: 类别名称列表
            normalize: 是否归一化显示
            title: 标题
            save: 是否保存

        Returns:
            matplotlib Figure
        """
        if class_names is None:
            class_names = self.CLASS_NAMES[:cm.shape[0]]

        if normalize:
            cm_display = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1)
        else:
            cm_display = cm.copy()

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm_display, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=class_names,
            yticklabels=class_names,
            title=title,
            xlabel="Predicted",
            ylabel="True",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # 在格子上标注数值
        fmt = ".2f" if normalize else "d"
        thresh = cm_display.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], fmt) if not normalize else format(cm_display[i, j], ".2f"),
                       ha="center", va="center",
                       color="white" if cm_display[i, j] > thresh else "black",
                       fontsize=9)

        fig.tight_layout()

        if save:
            save_path = self.output_dir / "confusion_matrix.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[可视化] 混淆矩阵已保存: {save_path}")

        return fig

    def plot_defect_distribution(
        self,
        counts: Dict[str, int],
        title: str = "晶圆缺陷类别分布",
        save: bool = True,
    ) -> plt.Figure:
        """
        绘制缺陷类别分布

        Args:
            counts: {缺陷类型: 数量}
            title: 标题
            save: 是否保存

        Returns:
            Figure
        """
        names = list(counts.keys())
        values = list(counts.values())
        colors = self.CLASS_COLORS[:len(names)]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 柱状图
        bars = ax1.bar(names, values, color=colors, edgecolor="white", linewidth=1.2)
        ax1.set_xlabel("缺陷类型", fontsize=12)
        ax1.set_ylabel("数量", fontsize=12)
        ax1.set_title("缺陷数量分布", fontsize=13, fontweight="bold")
        ax1.tick_params(axis="x", rotation=30)
        for bar, val in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                    str(val), ha="center", fontsize=10, fontweight="bold")

        # 饼图
        wedges, texts, autotexts = ax2.pie(
            values, labels=names, autopct="%1.1f%%",
            colors=colors, startangle=90,
            textprops={"fontsize": 10}
        )
        ax2.set_title("缺陷类型占比", fontsize=13, fontweight="bold")

        fig.suptitle(title, fontsize=15, fontweight="bold")
        plt.tight_layout()

        if save:
            save_path = self.output_dir / "defect_distribution.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[可视化] 缺陷分布已保存: {save_path}")

        return fig

    def plot_detection_results(
        self,
        image: np.ndarray,
        detections: List,
        class_names: List[str] = None,
        save_path: str = None,
    ) -> plt.Figure:
        """
        可视化检测结果：在图像上绘制bbox和标签

        Args:
            image: (H, W, 3) 图像
            detections: 检测结果列表
            class_names: 类别名称
            save_path: 保存路径

        Returns:
            Figure
        """
        if class_names is None:
            class_names = self.CLASS_NAMES

        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(image)

        for det in detections:
            if hasattr(det, "bbox"):
                x1, y1, x2, y2 = det.bbox
                cls_name = det.class_name
                conf = det.confidence
            elif isinstance(det, dict):
                x1, y1, x2, y2 = det["bbox"]
                cls_name = det.get("class_name", class_names[det.get("class_id", 0)])
                conf = det.get("confidence", 0)
            else:
                continue

            w, h = x2 - x1, y2 - y1
            color = self.CLASS_COLORS[det.class_id % len(self.CLASS_COLORS)] if hasattr(det, "class_id") else "#2ecc71"

            rect = patches.Rectangle(
                (x1, y1), w, h, linewidth=2,
                edgecolor=color, facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(x1, y1 - 5, f"{cls_name}: {conf:.2f}",
                   fontsize=10, color="white", weight="bold",
                   bbox=dict(boxstyle="round", facecolor=color, alpha=0.8))

        ax.axis("off")
        ax.set_title(f"晶圆缺陷检测结果 ({len(detections)} 处缺陷)", fontsize=13, fontweight="bold")

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[可视化] 检测结果已保存: {save_path}")

        return fig

    def plot_pr_curve(
        self,
        precision: np.ndarray,
        recall: np.ndarray,
        ap_per_class: Dict[str, float],
        mAP: float = 0.0,
        save: bool = True,
    ) -> plt.Figure:
        """
        绘制Precision-Recall曲线

        Args:
            precision: 精度数组
            recall: 召回数组
            ap_per_class: 各类别AP
            mAP: 平均精度均值
            save: 是否保存

        Returns:
            Figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        for class_name, ap in ap_per_class.items():
            ax.plot(recall, precision, linewidth=1.5, label=f"{class_name} (AP={ap:.3f})")

        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title(f"Precision-Recall Curve (mAP@0.5={mAP:.3f})", fontsize=13, fontweight="bold")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.legend(loc="lower left", fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / "pr_curve.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[可视化] PR曲线已保存: {save_path}")

        return fig

    def plot_wafer_heatmap(
        self,
        wafer_map: np.ndarray,
        title: str = "晶圆缺陷热力图",
        save: bool = True,
    ) -> plt.Figure:
        """
        绘制晶圆缺陷热力图

        Args:
            wafer_map: 2D晶圆bin map
            title: 标题
            save: 是否保存

        Returns:
            Figure
        """
        fig, ax = plt.subplots(figsize=(8, 8))

        # 创建圆形mask模拟晶圆
        h, w = wafer_map.shape
        cy, cx = h // 2, w // 2
        radius = min(h, w) // 2 - 2
        yy, xx = np.ogrid[:h, :w]
        mask = ((xx - cx)**2 + (yy - cy)**2) <= radius**2

        masked_data = np.where(mask, wafer_map, np.nan)

        im = ax.imshow(masked_data, cmap="hot", interpolation="nearest")
        ax.axis("off")
        ax.set_title(title, fontsize=14, fontweight="bold")

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("缺陷严重度", fontsize=11)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / "wafer_heatmap.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[可视化] 热力图已保存: {save_path}")

        return fig

    def create_dashboard(
        self,
        training_history: Dict,
        cm: np.ndarray,
        defect_counts: Dict[str, int],
        metrics: Dict[str, float],
        title: str = "晶圆缺陷检测 - 综合评估报告",
        save: bool = True,
    ) -> plt.Figure:
        """
        创建综合评估Dashboard

        Args:
            training_history: 训练历史
            cm: 混淆矩阵
            defect_counts: 缺陷分布
            metrics: 评估指标
            title: 标题
            save: 是否保存

        Returns:
            Figure
        """
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

        # 1. Loss曲线 (左上, 占2列)
        ax1 = fig.add_subplot(gs[0, :2])
        if training_history:
            for name, values in training_history.items():
                if "loss" in name.lower():
                    ax1.plot(values, label=name, linewidth=1.5)
            ax1.set_title("训练Loss曲线", fontsize=12, fontweight="bold")
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Loss")
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # 2. mAP曲线 (右上)
        ax2 = fig.add_subplot(gs[0, 2])
        if training_history:
            map_vals = training_history.get("mAP50", [])
            if map_vals:
                ax2.plot(map_vals, "g-", linewidth=2)
                ax2.set_title("mAP@0.5 曲线", fontsize=12, fontweight="bold")
                ax2.set_xlabel("Epoch")
                ax2.set_ylabel("mAP")
                ax2.grid(True, alpha=0.3)

        # 3. 混淆矩阵 (中左, 占2列)
        ax3 = fig.add_subplot(gs[1, :2])
        if cm is not None and cm.size > 0:
            cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1)
            im = ax3.imshow(cm_norm, cmap="Blues", aspect="auto")
            ax3.set_title("归一化混淆矩阵", fontsize=12, fontweight="bold")
            class_names = self.CLASS_NAMES[:cm.shape[0]]
            ax3.set_xticks(range(len(class_names)))
            ax3.set_yticks(range(len(class_names)))
            ax3.set_xticklabels(class_names, rotation=45, ha="right")
            ax3.set_yticklabels(class_names)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    text = f"{cm[i,j]}" if cm_norm[i,j] < 0.5 else f"{cm[i,j]}\n({cm_norm[i,j]:.2f})"
                    ax3.text(j, i, text, ha="center", va="center",
                            color="white" if cm_norm[i,j] > 0.5 else "black", fontsize=8)
            plt.colorbar(im, ax=ax3)

        # 4. 缺陷分布 (中右)
        ax4 = fig.add_subplot(gs[1, 2])
        if defect_counts:
            names = list(defect_counts.keys())
            vals = list(defect_counts.values())
            colors = self.CLASS_COLORS[:len(names)]
            ax4.barh(names, vals, color=colors, edgecolor="white")
            ax4.set_title("缺陷类型分布", fontsize=12, fontweight="bold")
            ax4.set_xlabel("数量")

        # 5. 指标汇总表格 (底部)
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis("off")
        if metrics:
            table_data = []
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    table_data.append([k, f"{v:.4f}"])
                else:
                    table_data.append([k, str(v)])
            if table_data:
                n_rows = min(len(table_data), 10)
                table = ax5.table(
                    cellText=table_data[:n_rows],
                    colLabels=["指标", "数值"],
                    cellLoc="center",
                    loc="center",
                    colWidths=[0.25, 0.25],
                )
                table.auto_set_font_size(False)
                table.set_fontsize(10)
                table.scale(1, 1.5)
                for i in range(min(n_rows, len(table_data))):
                    for j in range(2):
                        table[(i, j)].set_facecolor("#f8f9fa" if i % 2 == 0 else "white")
            ax5.set_title("评估指标汇总", fontsize=12, fontweight="bold", y=0.95)

        fig.suptitle(title, fontsize=16, fontweight="bold", y=1.01)

        if save:
            save_path = self.output_dir / "dashboard.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[可视化] Dashboard已保存: {save_path}")

        return fig


def plot_training_curves(history: Dict, output_dir: str = "./runs/visualization"):
    """便捷函数：绘制训练曲线"""
    vis = Visualizer(output_dir)
    return vis.plot_training_curves(history)


def plot_defect_distribution(counts: Dict[str, int], output_dir: str = "./runs/visualization"):
    """便捷函数：绘制缺陷分布"""
    vis = Visualizer(output_dir)
    return vis.plot_defect_distribution(counts)
