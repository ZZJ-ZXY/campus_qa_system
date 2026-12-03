import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from base.config import config


BASE_DIR = Path(__file__).resolve().parent.parent


def setup_logging(log_file: str = config.LOG_FILE) -> logging.Logger:
    """创建 CampusQA 全局日志对象。"""
    log_path = BASE_DIR / log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("CampusQA")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # 防止模块被重复导入时添加多个 Handler
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - "
        "%(filename)s:%(lineno)d - %(message)s"
    )

    # 单文件最大 10MB，最多保留 5 个历史文件
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = setup_logging()


if __name__ == "__main__":
    logger.info("CampusQA 日志模块运行正常")
    logger.warning("这是一条测试警告")
    logger.error("这是一条测试错误")
