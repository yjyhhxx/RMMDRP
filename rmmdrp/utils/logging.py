"""日志工具。"""
import logging
import os


def setup_logger(log_dir, name="RMMDRP"):
    """配置日志，返回两个 logger：

    - console logger：同时输出到 log_dir/train.log 与控制台；
    - file-only logger：仅输出到 log_dir/train.log，用于 tqdm 进度条循环内的高频日志，
      避免污染进度条刷新。
    """
    os.makedirs(log_dir, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    log_file = os.path.join(log_dir, "train.log")

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    file_only = logging.getLogger(f"{name}.file")
    file_only.setLevel(logging.INFO)
    file_only.propagate = False
    if file_only.handlers:
        file_only.handlers.clear()
    file_only_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_only_handler.setFormatter(formatter)
    file_only.addHandler(file_only_handler)

    return logger, file_only
