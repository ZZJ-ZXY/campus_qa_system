from __future__ import annotations

import configparser
import os
from pathlib import Path


# 当前文件为 base/config.py，因此上一级目录是项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    """读取并保存 CampusQA 的全部配置。"""

    def __init__(self, config_file: str = "config.ini") -> None:
        self.config_path = BASE_DIR / config_file

        self.config = configparser.ConfigParser(interpolation=None)
        self.config.read(self.config_path, encoding="utf-8")

        if not self.config.sections():
            raise FileNotFoundError(
                f"配置文件未找到或内容为空：{self.config_path}"
            )

        # ==================== MySQL ====================
        self.MYSQL_HOST = os.getenv(
            "CAMPUS_MYSQL_HOST",
            self.config.get("mysql", "host", fallback="localhost"),
        )
        self.MYSQL_PORT = self.config.getint("mysql", "port", fallback=3306)
        self.MYSQL_USER = os.getenv(
            "CAMPUS_MYSQL_USER",
            self.config.get("mysql", "user", fallback="root"),
        )
        self.MYSQL_PASSWORD = os.getenv(
            "CAMPUS_MYSQL_PASSWORD",
            self.config.get("mysql", "password", fallback=""),
        )
        self.MYSQL_DATABASE = os.getenv(
            "CAMPUS_MYSQL_DATABASE",
            self.config.get("mysql", "database", fallback="campus_qa"),
        )
        self.MYSQL_CHARSET = self.config.get(
            "mysql", "charset", fallback="utf8mb4"
        )

        # ==================== Redis ====================
        self.REDIS_HOST = self.config.get("redis", "host", fallback="localhost")
        self.REDIS_PORT = self.config.getint("redis", "port", fallback=6379)
        self.REDIS_PASSWORD = (
            self.config.get("redis", "password", fallback="") or None
        )
        self.REDIS_DB = self.config.getint("redis", "db", fallback=1)

        # ==================== 日志 ====================
        self.LOG_FILE = self.config.get(
            "logger", "log_file", fallback="logs/app.log"
        )

        # ==================== 本地模型 ====================
        self.BERT_QUERY_CLASSIFIER_DIR = self.config.get(
            "models",
            "bert_query_classifier",
            fallback=r"D:\APP\Model\bert_campus_intent",
        )
        self.BGE_M3_DIR = self.config.get(
            "models",
            "bge_m3",
            fallback=r"D:\APP\Model\bge-m3",
        )
        self.BGE_RERANKER_DIR = self.config.get(
            "models",
            "bge_reranker",
            fallback=r"D:\APP\Model\bge-reranker-large",
        )

        # ==================== Milvus ====================
        self.MILVUS_URI = os.getenv(
            "MILVUS_URI",
            self.config.get(
                "milvus", "uri", fallback="http://localhost:19530"
            ),
        )
        self.MILVUS_DATABASE_NAME = os.getenv(
            "MILVUS_DATABASE_NAME",
            self.config.get(
                "milvus", "database_name", fallback="campus_qa"
            ),
        )
        self.MILVUS_COLLECTION_NAME = os.getenv(
            "MILVUS_COLLECTION_NAME",
            self.config.get(
                "milvus",
                "collection_name",
                fallback="campus_knowledge_demo_v1",
            ),
        )

        # ==================== 大模型 ====================
        self.LLM_MODEL = self.config.get(
            "llm", "model", fallback="deepseek-chat"
        )
        self.LLM_API_KEY = os.getenv(
            "DEEPSEEK_API_KEY",
            self.config.get("llm", "llm_api_key", fallback=""),
        )
        self.LLM_BASE_URL = os.getenv(
            "DEEPSEEK_BASE_URL",
            self.config.get(
                "llm",
                "llm_base_url",
                fallback="https://api.deepseek.com",
            ),
        )

        # ==================== 检索参数 ====================
        self.PARENT_CHUNK_SIZE = self.config.getint(
            "retrieval", "parent_chunk_size", fallback=1200
        )
        self.CHILD_CHUNK_SIZE = self.config.getint(
            "retrieval", "child_chunk_size", fallback=300
        )
        self.CHUNK_OVERLAP = self.config.getint(
            "retrieval", "chunk_overlap", fallback=50
        )
        self.RETRIEVAL_K = self.config.getint(
            "retrieval", "retrieval_k", fallback=3
        )
        self.CANDIDATE_M = self.config.getint(
            "retrieval", "candidate_m", fallback=2
        )
        self.RERANK_SCORE_THRESHOLD = self.config.getfloat(
            "retrieval",
            "rerank_score_threshold",
            fallback=0.2,
        )

        # ==================== 业务分类 ====================
        sources_text = self.config.get(
            "app",
            "valid_sources",
            fallback=(
                "academic,scholarship,employment,dorm,"
                "campus_card,campus_service"
            ),
        )
        self.VALID_SOURCES = [
            item.strip()
            for item in sources_text.split(",")
            if item.strip()
        ]

        self.SOURCE_LABELS = {
            "academic": "教务",
            "scholarship": "奖助",
            "employment": "就业",
            "dorm": "宿舍",
            "campus_card": "校园卡",
            "campus_service": "校园服务",
        }

        self.CUSTOMER_SERVICE_PHONE = self.config.get(
            "app",
            "customer_service_phone",
            fallback="请咨询学校相关部门",
        )
        knowledge_dir_text = self.config.get(
            "app",
            "knowledge_dir",
            fallback="rag/demo_data",
        )
        self.KNOWLEDGE_DIR = (
            BASE_DIR / knowledge_dir_text
        ).resolve()


# 全局唯一配置对象
config = Config()


if __name__ == "__main__":
    print("项目根目录：", BASE_DIR)
    print("配置文件：", config.config_path)
    print("MySQL：", config.MYSQL_HOST, config.MYSQL_DATABASE)
    print(
        "Redis：",
        config.REDIS_HOST,
        config.REDIS_PORT,
        "DB",
        config.REDIS_DB,
    )
    print("Milvus：", config.MILVUS_URI, config.MILVUS_COLLECTION_NAME)
    print("业务分类：", config.VALID_SOURCES)
    print("数据库密码和 API Key 不在控制台输出")
