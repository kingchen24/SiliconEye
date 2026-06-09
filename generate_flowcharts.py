"""
全流程可视化架构图生成器
=======================
生成晶圆缺陷检测系统的完整流程架构图,
包含: 总体架构 / 数据流 / 训练流程 / 推理部署 / 技术栈
所有图表输出中英文双语版本, 清晰展示项目工作思路。
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc, Circle
import matplotlib.patches as patches
import numpy as np
from pathlib import Path

# ============================================================
# 全局样式
# ============================================================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 统一配色方案 - 专业科技风
COLORS = {
    "bg": "#0B1120",           # 深蓝黑背景
    "primary": "#1E3A5F",      # 主色调-深蓝
    "secondary": "#2E86C1",    # 辅助蓝
    "accent": "#E74C3C",       # 强调红
    "success": "#27AE60",      # 成功绿
    "warning": "#F39C12",      # 警告橙
    "info": "#17A2B8",         # 信息青
    "purple": "#8E44AD",       # 紫色
    "light": "#D6EAF8",        # 浅蓝
    "white": "#ECF0F1",        # 浅灰白
    "text": "#2C3E50",         # 深色文字
    "text_light": "#ECF0F1",   # 浅色文字
    "box_data": "#2980B9",     # 数据模块
    "box_model": "#8E44AD",    # 模型模块
    "box_train": "#27AE60",    # 训练模块
    "box_infer": "#E67E22",    # 推理模块
    "box_vis": "#16A085",      # 可视化模块
    "box_deploy": "#C0392B",   # 部署模块
}

OUTPUT_DIR = Path("./docs")


def create_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_rounded_box(ax, x, y, w, h, color, text="", text_color="white", fontsize=10, alpha=0.9):
    """绘制带圆角的矩形"""
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.1", facecolor=color,
        edgecolor="white", linewidth=1.5, alpha=alpha
    )
    ax.add_patch(box)
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
               color=text_color, fontweight="bold")


def draw_arrow(ax, x1, y1, x2, y2, color="white", lw=1.5, style="simple"):
    """绘制箭头"""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
               arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                              connectionstyle="arc3,rad=0"))


def draw_curved_arrow(ax, x1, y1, x2, y2, color="white", lw=1.5, rad=0.3):
    """绘制曲线箭头"""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
               arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                              connectionstyle=f"arc3,rad={rad}"))


# ============================================================
# 图1: 系统总体架构图 (System Architecture)
# ============================================================
def draw_overall_architecture():
    """绘制系统总体架构图 - 五层架构"""
    fig, ax = plt.subplots(1, 1, figsize=(20, 14))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 14)
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    # 标题
    ax.text(10, 13.3, "[!] SiliconEye  晶圆缺陷智能检测系统  总体架构",
            ha="center", va="center", fontsize=20, color="white", fontweight="bold")
    ax.text(10, 12.5, "SiliconEye — Wafer Defect Intelligent Detection System Architecture",
            ha="center", va="center", fontsize=12, color=COLORS["secondary"])

    # ===== Layer 1: 数据层 =====
    ay = 10.8
    draw_rounded_box(ax, 10, ay, 18.5, 1.8, COLORS["box_data"],
                    "  数据层 Data Layer", "white", 13)

    boxes_data = [
        (3, ay-0.1, "WM-811K\n数据集", COLORS["secondary"]),
        (7.5, ay-0.1, "模拟数据\n生成器", COLORS["secondary"]),
        (12, ay-0.1, "数据增强\nPipeline", COLORS["secondary"]),
        (16.5, ay-0.1, "YOLO格式\n转换", COLORS["secondary"]),
    ]
    for bx, by, txt, bc in boxes_data:
        draw_rounded_box(ax, bx, by, 3.5, 1.0, bc, txt, "white", 8)

    # 数据层箭头
    for i in range(3):
        draw_arrow(ax, boxes_data[i][0]+1.8, boxes_data[i][1],
                   boxes_data[i+1][0]-1.8, boxes_data[i+1][1], COLORS["light"], 1.5)

    # ===== Layer 2: 模型层 =====
    by = 8.2
    draw_rounded_box(ax, 10, by, 18.5, 1.8, COLORS["box_model"],
                    "  模型层 Model Layer", "white", 13)

    draw_rounded_box(ax, 5, by-0.1, 6, 1.0, COLORS["purple"],
                    "YOLOv11 (n/s/m/l/x)\nBackbone + Neck + Head", "white", 9)
    draw_rounded_box(ax, 15, by-0.1, 6, 1.0, COLORS["purple"],
                    "预训练权重迁移\nCOCO → SiliconEye", "white", 9)

    # ===== Layer 3: 训练层 =====
    ty = 5.6
    draw_rounded_box(ax, 10, ty, 18.5, 1.8, COLORS["box_train"],
                    "  训练引擎 Training Engine", "white", 13)

    train_parts = [
        (2.5, ty-0.1, "AMP\n混合精度", COLORS["success"]),
        (6, ty-0.1, "AdamW\n优化器", COLORS["success"]),
        (9.5, ty-0.1, "余弦退火\nLR调度", COLORS["success"]),
        (13, ty-0.1, "早停\nEarlyStop", COLORS["success"]),
        (16.5, ty-0.1, "梯度\n裁剪", COLORS["success"]),
    ]
    for bx, by2, txt, bc in train_parts:
        draw_rounded_box(ax, bx, by2, 3, 1.0, bc, txt, "white", 7.5)

    # ===== Layer 4: 推理层 =====
    iy = 3.0
    draw_rounded_box(ax, 10, iy, 18.5, 1.8, COLORS["box_infer"],
                    "  推理部署 Inference & Deploy", "white", 13)

    draw_rounded_box(ax, 3.5, iy-0.1, 5, 1.0, COLORS["warning"],
                    "PyTorch/YOLO 推理\n单张 · 批量", "white", 9)
    draw_rounded_box(ax, 10, iy-0.1, 5, 1.0, COLORS["warning"],
                    "ONNX Runtime\n跨平台高效推理", "white", 9)
    draw_rounded_box(ax, 16.5, iy-0.1, 5, 1.0, COLORS["warning"],
                    "TorchScript\nC++ 部署", "white", 9)

    # ===== Layer 5: 可视化层 =====
    vy = 0.5
    draw_rounded_box(ax, 10, vy, 18.5, 1.5, COLORS["box_vis"],
                    "  可视化分析 Visualization", "white", 13)

    draw_rounded_box(ax, 4, vy+0.05, 4.5, 0.8, COLORS["info"],
                    "训练曲线 · Loss/mAP", "white", 8)
    draw_rounded_box(ax, 10, vy+0.05, 4.5, 0.8, COLORS["info"],
                    "混淆矩阵 · PR曲线", "white", 8)
    draw_rounded_box(ax, 16, vy+0.05, 4.5, 0.8, COLORS["info"],
                    "Dashboard · 检测热力图", "white", 8)

    # 层间连接箭头
    layer_ys = [ay+0.9, ay-0.9, by+0.9, by-0.9, ty+0.9, ty-0.9, iy+0.9, iy-0.9]
    for j in range(0, len(layer_ys)-1, 2):
        draw_arrow(ax, 10, layer_ys[j], 10, layer_ys[j+1], COLORS["secondary"], 2)

    # 循环反馈箭头 (右侧)
    ax.annotate("", xy=(19.8, ay+0.9), xytext=(19.8, vy-0.8),
               arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=2,
                              connectionstyle="arc3,rad=-0.05"))
    ax.text(20.5, 5.5, "反馈\n迭代", ha="center", va="center",
           fontsize=9, color=COLORS["accent"], fontweight="bold", rotation=90)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "01_system_architecture.png", dpi=200,
               bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print("[√] 总体架构图 已生成")


# ============================================================
# 图2: 数据处理流程图 (Data Pipeline)
# ============================================================
def draw_data_pipeline():
    """绘制数据处理流水线 - 从原始数据到训练输入"""
    fig, ax = plt.subplots(1, 1, figsize=(20, 10))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    ax.text(10, 9.5, " 数据预处理流水线 Data Preprocessing Pipeline",
            ha="center", fontsize=18, color="white", fontweight="bold")

    # 阶段1: 原始数据
    bx, by = 2, 7
    draw_rounded_box(ax, bx, by, 3.5, 2.5, COLORS["box_data"],
                    "原始数据\n━━━━━━━━━\nWM-811K\n晶圆Bin Map\n8类缺陷标签", "white", 9)

    # 阶段2: 检测缺陷区域
    bx2, by2 = 7, 7
    draw_rounded_box(ax, bx2, by2, 3.5, 2.5, COLORS["info"],
                    "缺陷区域检测\n━━━━━━━━━\n多阈值二值化\n连通域分析\n形态学滤波", "white", 9)

    # 阶段3: 生成bbox
    bx3, by3 = 12, 7
    draw_rounded_box(ax, bx3, by3, 3.5, 2.5, COLORS["box_model"],
                    "边界框生成\n━━━━━━━━━\n连通域 → BBox\nYOLO格式归一化\nNMS去重合并", "white", 9)

    # 阶段4: 视觉化
    bx4, by4 = 17, 7
    draw_rounded_box(ax, bx4, by4, 3.5, 2.5, COLORS["success"],
                    "图像可视化\n━━━━━━━━━\nJET Colormap\n640×640 Resize\n3通道RGB输出", "white", 9)

    # 箭头连接
    for i in range(3):
        x1 = [bx, bx2, bx3][i] + 1.8
        x2 = [bx2, bx3, bx4][i] - 1.8
        draw_arrow(ax, x1, by, x2, by, COLORS["secondary"], 2)

    # 阶段5: 数据增强
    bx5, by5 = 5, 3.5
    draw_rounded_box(ax, bx5, by5, 4, 3, COLORS["warning"],
                    "数据增强 Augmentation\n━━━━━━━━━━━━━━\n空间变换: 旋转/翻转/缩放\n像素增强: HSV/CLAHE/噪声\n混合增强: Mosaic/MixUp\n类别平衡: 加权采样", "white", 9)

    # 阶段6: 数据划分
    bx6, by6 = 12, 3.5
    draw_rounded_box(ax, bx6, by6, 3.5, 2, COLORS["box_train"],
                    "数据集划分\n━━━━━━━━━\n训练集 70%\n验证集 15%\n测试集 15%", "white", 9)

    # 阶段7: 输出
    bx7, by7 = 17.5, 3.5
    draw_rounded_box(ax, bx7, by7, 3.5, 2, COLORS["success"],
                    "YOLO输入\n━━━━━━━━━\n图像: (3,640,640)\n标签: [cls,cx,cy,w,h]", "white", 9)

    # 箭头
    draw_arrow(ax, bx4, by4-1.2, bx5, by5+1.5, COLORS["secondary"], 2)
    draw_arrow(ax, bx5+2, by5, bx6-1.8, by6+0.5, COLORS["secondary"], 2)
    draw_arrow(ax, bx6+1.8, by6+0.5, bx7-1.8, by7+1, COLORS["secondary"], 2)

    # 数据统计
    draw_rounded_box(ax, 10, 1.2, 16, 1.2, COLORS["primary"],
                    "数据规模: 8类缺陷 × 200样本/类 = 1600 模拟样本 | 训练1200 | 验证200 | 测试200",
                    "white", 10)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "02_data_pipeline.png", dpi=200,
               bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print("[√] 数据流图 已生成")


# ============================================================
# 图3: 训练流程图 (Training Pipeline)
# ============================================================
def draw_training_pipeline():
    """训练流程 + 验证 + 早停完整循环"""
    fig, ax = plt.subplots(1, 1, figsize=(18, 12))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12)
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    ax.text(9, 11.5, " 训练流水线 Training Pipeline",
            ha="center", fontsize=18, color="white", fontweight="bold")

    # 中心训练循环
    cx, cy = 9, 6.5
    circle = Circle((cx, cy), 2.5, facecolor=COLORS["box_train"], edgecolor="white",
                   linewidth=2, alpha=0.9)
    ax.add_patch(circle)
    ax.text(cx, cy+0.5, "训练循环", ha="center", fontsize=14, color="white", fontweight="bold")
    ax.text(cx, cy-0.2, "Training Loop", ha="center", fontsize=10, color=COLORS["light"])
    ax.text(cx, cy-1, "150 Epochs × 16 Batch", ha="center", fontsize=9, color=COLORS["light"])

    # 环绕的组件
    components = [
        # (angle_deg, radius, color, text)
        (270, 5.5, COLORS["box_data"], "数据加载\nDataLoader\n16 batch"),
        (315, 5.5, COLORS["secondary"], "数据增强\nAugmentation\n随机变换"),
        (0, 5.5, COLORS["box_model"], "模型前向\nYOLOv11\nBackbone→Head"),
        (45, 5.5, COLORS["purple"], "损失计算\nCIoU+BCE\n+DFL Loss"),
        (90, 5.5, COLORS["warning"], "反向传播\n梯度计算\nAMP混合精度"),
        (135, 5.5, COLORS["success"], "参数更新\nAdamW优化\n梯度裁剪"),
        (180, 5.5, COLORS["info"], "学习率调度\nCosine Anneal\nWarmUp"),
        (225, 5.5, COLORS["accent"], "验证评估\nmAP计算\n模型保存"),
    ]

    for angle, radius, color, text in components:
        rad = np.radians(angle)
        bx = cx + radius * np.cos(rad)
        by = cy + radius * np.sin(rad)
        draw_rounded_box(ax, bx, by, 3.2, 1.8, color, text, "white", 8)

        # 箭头从圆到组件
        ax_rad = np.radians(angle)
        sx = cx + 2.5 * np.cos(ax_rad)
        sy = cy + 2.5 * np.sin(ax_rad)
        ex = bx - 1.5 * np.cos(ax_rad)
        ey = by - 0.8 * np.sin(ax_rad)
        draw_arrow(ax, sx, sy, ex, ey, COLORS["secondary"], 1)

    # 早停机制（底部）
    es_y = 1.5
    draw_rounded_box(ax, 9, es_y, 14, 2, COLORS["primary"],
                    " 早停机制 Early Stopping\n"
                    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    "Patience=20轮 | 监控mAP@0.5 | 最佳模型自动保存 | 防止过拟合",
                    "white", 9)

    # 损失跟踪
    draw_rounded_box(ax, 2.5, 9.5, 4, 1.2, COLORS["primary"],
                    " TensorBoard\n实时监控", "white", 9)
    draw_arrow(ax, 4, 9.5, 6.5, 6.5, COLORS["secondary"], 1)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "03_training_pipeline.png", dpi=200,
               bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print("[√] 训练流程图 已生成")


# ============================================================
# 图4: 推理与部署流程
# ============================================================
def draw_inference_deploy():
    """推理部署全流程"""
    fig, ax = plt.subplots(1, 1, figsize=(18, 10))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    ax.text(9, 9.5, " 推理部署流程 Inference & Deployment",
            ha="center", fontsize=18, color="white", fontweight="bold")

    # 输入端
    draw_rounded_box(ax, 3, 7, 4, 2, COLORS["box_data"],
                    "输入 Input\n━━━━━━\n单张图像 / 文件夹\n晶圆Map / 相机采集\n.jpg .png .bmp", "white", 9)

    # YOLO推理
    draw_rounded_box(ax, 9, 7, 4.5, 2.5, COLORS["box_model"],
                    "YOLO推理引擎\n━━━━━━━━━\n特征提取 → 多尺度预测\n640×640 输入\n置信度过滤 + NMS\n输出: [bbox, class, conf]", "white", 9)

    # ONNX推理
    draw_rounded_box(ax, 15, 7, 3.5, 2.5, COLORS["warning"],
                    "ONNX Runtime\n━━━━━━━━━\n跨平台引擎\nCPU/GPU优化\nFP16加速\n低延迟部署", "white", 8)

    # 箭头
    draw_arrow(ax, 5, 7, 6.7, 7, COLORS["secondary"], 2)
    draw_arrow(ax, 11.2, 7, 13.2, 7, COLORS["secondary"], 2)

    # 后处理
    draw_rounded_box(ax, 9, 3.5, 12, 2.5, COLORS["success"],
                    "后处理 & 输出 Post-processing\n"
                    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    "检测框绘制 · 置信度标注 · 缺陷统计 · JSON报告 · 可视化图像保存",
                    "white", 10)

    draw_arrow(ax, 9, 5.7, 9, 4.8, COLORS["secondary"], 2)

    # 部署方案
    draw_rounded_box(ax, 2.5, 3.5, 4, 2.5, COLORS["accent"],
                    "部署方案\n━━━━━━\nPyTorch .pt\nONNX .onnx\nTorchScript\nOpenVINO\nTensorRT", "white", 9)

    draw_arrow(ax, 4.5, 4.8, 9, 4.8, COLORS["accent"], 1.5)

    # 底部: 性能指标
    draw_rounded_box(ax, 9, 1.2, 16, 1.2, COLORS["primary"],
                    "推理性能: GPU ~5ms/图 | CPU ~30ms/图 | 支持批量处理 | 置信度/类别阈值可调",
                    "white", 10)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "04_inference_deploy.png", dpi=200,
               bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print("[√] 推理部署图 已生成")


# ============================================================
# 图5: 项目技术全景图 (Tech Stack Overview)
# ============================================================
def draw_tech_stack():
    """技术栈全景图 - 适合HR理解的简洁版本"""
    fig, ax = plt.subplots(1, 1, figsize=(20, 12))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 12)
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    # 标题
    ax.text(10, 11.5, " SiliconEye  晶圆缺陷智能检测系统  项目技术全景",
            ha="center", fontsize=20, color="white", fontweight="bold")
    ax.text(10, 10.8, "SiliconEye — Full-Stack AI Solution for Wafer Defect Detection",
            ha="center", fontsize=12, color=COLORS["secondary"])

    # ===== 核心能力三层 =====
    # 层1: 深度学习框架
    frameworks = [
        (3.3, 9, 3, "PyTorch 2.0+\n深度学习框架", COLORS["accent"]),
        (6.7, 9, 3, "YOLOv11\n目标检测模型", COLORS["box_model"]),
        (10, 9, 3, "OpenCV 4.8+\n计算机视觉", COLORS["box_data"]),
        (13.3, 9, 3, "Ultralytics\n训练引擎", COLORS["box_train"]),
        (16.7, 9, 3, "ONNX Runtime\n推理部署", COLORS["warning"]),
    ]
    for bx, by, bw, txt, bc in frameworks:
        draw_rounded_box(ax, bx, by, bw, 1.8, bc, txt, "white", 10)

    # 层2: 数据与算法
    algos = [
        (2.5, 6.2, 3.5, "数据增强\nHSV·旋转·Mosaic", COLORS["info"]),
        (6.2, 6.2, 3.5, "损失函数\nCIoU+BCE+DFL", COLORS["purple"]),
        (10, 6.2, 3.5, "优化策略\nAdamW·AMP·余弦退火", COLORS["success"]),
        (13.8, 6.2, 3.5, "评估指标\nmAP·F1·混淆矩阵", COLORS["warning"]),
        (17.5, 6.2, 3.5, "早停机制\n防止过拟合", COLORS["accent"]),
    ]
    for bx, by, bw, txt, bc in algos:
        draw_rounded_box(ax, bx, by, bw, 1.5, bc, txt, "white", 9)

    # 层3: 工程化
    eng = [
        (3.3, 3.5, 4.5, "模块化架构设计\nconfig · data · model\ntrain · inference · utils", COLORS["secondary"]),
        (9, 3.5, 4.5, "命令行工具\nmain.py train/eval/infer\nexport/demo/viz", COLORS["box_train"]),
        (15, 3.5, 4.5, "TensorBoard\n训练可视化监控", COLORS["box_vis"]),
    ]
    for bx, by, bw, txt, bc in eng:
        draw_rounded_box(ax, bx, by, bw, 1.8, bc, txt, "white", 9)

    # 层4: 数据来源
    draw_rounded_box(ax, 10, 1.2, 16, 1.5, COLORS["primary"],
                    " WM-811K 公开晶圆数据集 · 8类缺陷 (Center/Donut/Edge-Loc/Edge-Ring/Loc/Scratch/Random/Near-full)",
                    "white", 10)

    # 连接线
    for y1, y2 in [(9-0.9, 6.2+0.8), (6.2-0.8, 3.5+0.9)]:
        draw_arrow(ax, 0.5, y1, 0.5, y2, COLORS["secondary"], 2)
        draw_arrow(ax, 19.5, y2, 19.5, y1, COLORS["secondary"], 2)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "05_tech_stack.png", dpi=200,
               bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print("[√] 技术栈图 已生成")


# ============================================================
# 图6: 项目价值与成果 (面向HR)
# ============================================================
def draw_project_value():
    """项目价值与成果展示 - 面向HR和管理层"""
    fig, ax = plt.subplots(1, 1, figsize=(20, 12))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 12)
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    ax.text(10, 11.5, " SiliconEye  晶圆缺陷智能检测系统  项目价值与成果",
            ha="center", fontsize=20, color="white", fontweight="bold")

    # 列1: 解决的问题
    ax.text(3.5, 10.5, " 解决的核心问题", ha="center", fontsize=14, color=COLORS["accent"], fontweight="bold")
    problems = [
        "人工检测效率低\n→ AI自动化检测",
        "缺陷分类不准确\n→ 深度学习精准分类",
        "缺乏定位能力\n→ YOLO精确定位bbox",
        "部署困难\n→ 一键导出ONNX",
    ]
    for i, p in enumerate(problems):
        draw_rounded_box(ax, 3.5, 9 - i*1.3, 5.5, 1.2, COLORS["box_data"], p, "white", 8.5)

    # 列2: 技术亮点
    ax.text(10, 10.5, " 技术创新点", ha="center", fontsize=14, color=COLORS["success"], fontweight="bold")
    highlights = [
        "Bin Map → YOLO格式\n自动bbox生成算法",
        "8种缺陷全覆盖\nCenter/Donut/Scratch等",
        "数据增强Pipeline\nMosaic+随机变换",
        "完整训练闭环\n早停+AMP+余弦退火",
        "多格式部署\nONNX/TorchScript",
    ]
    for i, h in enumerate(highlights):
        draw_rounded_box(ax, 10, 9 - i*1.1, 6, 1.0, COLORS["box_train"], h, "white", 8)

    # 列3: 工程能力
    ax.text(17, 10.5, " 工程化能力", ha="center", fontsize=14, color=COLORS["secondary"], fontweight="bold")
    engineering = [
        "模块化架构\nconfig/data/model分离",
        "CLI命令行工具\n6个子命令",
        "全流程可视化\nDashboard报告",
        "代码规范\n类型注解+文档",
    ]
    for i, e in enumerate(engineering):
        draw_rounded_box(ax, 17, 9 - i*1.2, 4.5, 1.1, COLORS["box_model"], e, "white", 8)

    # 底部: 量化成果
    ax.text(10, 3.5, " 项目量化成果", ha="center", fontsize=14, color=COLORS["warning"], fontweight="bold")

    metrics_boxes = [
        (2, 2, "17+\n源代码文件", COLORS["accent"]),
        (6, 2, "8类\n缺陷检测", COLORS["box_model"]),
        (10, 2, "1600+\n模拟样本", COLORS["box_train"]),
        (14, 2, "5种\n部署格式", COLORS["box_data"]),
        (18, 2, "6项\n可视化报告", COLORS["box_vis"]),
    ]
    for bx, by, txt, bc in metrics_boxes:
        draw_rounded_box(ax, bx, by, 3.5, 1.5, bc, txt, "white", 11)

    # 技能标签
    ax.text(10, 0.5, "技能标签: Python · PyTorch · YOLOv11 · OpenCV · ONNX · TensorBoard · Albumentations · Git",
            ha="center", fontsize=9, color=COLORS["light"])

    plt.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "06_project_value.png", dpi=200,
               bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print("[√] 项目价值图 已生成")


# ============================================================
# 图7: 流程工作思路总览 (一目了然版)
# ============================================================
def draw_workflow_overview():
    """一页纸看清全流程 - 横向时间线"""
    fig, ax = plt.subplots(1, 1, figsize=(22, 8))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 8)
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    ax.text(11, 7.5, "晶圆缺陷检测系统  全流程工作思路",
            ha="center", fontsize=20, color="white", fontweight="bold")

    # 5个阶段横向排列
    stages = [
        (2.2, 5, "阶段1\n━━━━\n 数据准备\nData Prep\nWM-811K加载\n模拟数据生成\nYOLO格式转换", COLORS["box_data"]),
        (5.9, 5, "阶段2\n━━━━\n 数据增强\nAugmentation\n空间/像素变换\nMosaic/MixUp\n类别平衡", COLORS["info"]),
        (9.6, 5, "阶段3\n━━━━\n 模型训练\nTraining\nYOLOv11 Backbone\nAMP · AdamW\n早停 · CosLR", COLORS["box_train"]),
        (13.3, 5, "阶段4\n━━━━\n 评估验证\nEvaluation\nmAP · F1 · PR\n混淆矩阵\nDashboard", COLORS["box_vis"]),
        (17, 5, "阶段5\n━━━━\n 推理部署\nDeployment\nYOLO .pt 推理\nONNX 导出\n跨平台部署", COLORS["warning"]),
    ]

    for bx, by, txt, bc in stages:
        draw_rounded_box(ax, bx, by, 3.2, 4, bc, txt, "white", 9)

    # 连接箭头
    for i in range(4):
        x1 = stages[i][0] + 1.6
        x2 = stages[i+1][0] - 1.6
        draw_arrow(ax, x1, 5, x2, 5, COLORS["secondary"], 2.5)
        ax.text((x1 + x2)/2, 5.8, f"→", ha="center", fontsize=16, color=COLORS["secondary"])

    # 时间线标注
    ax.text(2.2, 7.2, "数据层", ha="center", fontsize=9, color=COLORS["light"])
    ax.text(5.9, 7.2, "处理层", ha="center", fontsize=9, color=COLORS["light"])
    ax.text(9.6, 7.2, "训练层", ha="center", fontsize=9, color=COLORS["light"])
    ax.text(13.3, 7.2, "评估层", ha="center", fontsize=9, color=COLORS["light"])
    ax.text(17, 7.2, "部署层", ha="center", fontsize=9, color=COLORS["light"])

    # 底部总结
    draw_rounded_box(ax, 11, 1.2, 20, 1.8, COLORS["primary"],
                    " 项目价值: 将传统人工晶圆缺陷检测流程AI化 | 从数据到部署端到端自动化 | "
                    "支持8类缺陷自动识别与精确定位 | 多格式导出适配产线环境",
                    "white", 10)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "07_workflow_overview.png", dpi=200,
               bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print("[√] 全流程总览图 已生成")


def main():
    import os, sys
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    create_output_dir()
    print("=" * 50)
    print("  Generating full workflow visualization...")
    print("=" * 50)
    draw_overall_architecture()
    draw_data_pipeline()
    draw_training_pipeline()
    draw_inference_deploy()
    draw_tech_stack()
    draw_project_value()
    draw_workflow_overview()
    print("=" * 50)
    print(f"  All done! Charts saved to: {OUTPUT_DIR.absolute()}")
    print("=" * 50)


if __name__ == "__main__":
    main()
