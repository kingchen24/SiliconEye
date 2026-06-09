"""
日志模块
=======
统一的多级日志系统，支持控制台+文件输出。
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str = "wafer_defect",
    log_dir: str = "./runs/logs",
    level: str = "INFO",
    console: bool = True,
    file: bool = True,
) -> logging.Logger:
    """
    配置并获取日志器

    Args:
        name: 日志器名称
        log_dir: 日志文件目录
        level: 日志级别 (DEBUG/INFO/WARNING/ERROR)
        console: 是否输出到控制台
        file: 是否输出到文件

    Returns:
        logger实例
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 避免重复handler
    if logger.handlers:
        return logger

    # 格式
    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(fmt)
        logger.addHandler(console_handler)

    # 文件handler
    if file:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            log_path / f"{name}_{timestamp}.log",
            encoding="utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger
