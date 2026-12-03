from __future__ import annotations

import json

import redis

from base.config import config
from base.logger import logger


# 使用项目命名空间，避免与旧项目缓存冲突
KEY_NAMESPACE = "campus_qa"
FAQ_ITEMS_KEY = f"{KEY_NAMESPACE}:faq:items:v1"
FAQ_TOKENS_KEY = f"{KEY_NAMESPACE}:faq:tokens:v1"


class RedisClient:
    """负责缓存FAQ数据、分词结果和精确答案。"""

    def __init__(self) -> None:
        try:
            self.client = redis.Redis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                password=config.REDIS_PASSWORD,
                db=config.REDIS_DB,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )

            # redis.Redis创建对象时不一定立刻连接，因此主动检查
            self.client.ping()

            logger.info(
                "Redis连接成功：%s:%s/DB%s",
                config.REDIS_HOST,
                config.REDIS_PORT,
                config.REDIS_DB,
            )
        except redis.RedisError:
            logger.exception("Redis连接失败")
            raise

    def set_data(
        self,
        key: str,
        value: object,
        expire_seconds: int | None = None,
    ) -> bool:
        """把Python对象序列化为JSON并写入Redis。"""
        try:
            raw_value = json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )

            if expire_seconds:
                self.client.setex(
                    key,
                    expire_seconds,
                    raw_value,
                )
            else:
                self.client.set(key, raw_value)

            return True
        except redis.RedisError:
            logger.exception("Redis写入失败：%s", key)
            return False

    def get_data(self, key: str) -> object | None:
        """读取Redis中的JSON数据。"""
        try:
            raw_value = self.client.get(key)
            if raw_value is None:
                return None

            return json.loads(raw_value)
        except (redis.RedisError, json.JSONDecodeError):
            logger.exception("Redis读取失败：%s", key)
            return None

    def delete(self, *keys: str) -> int:
        """删除一个或多个缓存键。"""
        if not keys:
            return 0

        try:
            return int(self.client.delete(*keys))
        except redis.RedisError:
            logger.exception("Redis删除失败")
            return 0

    def get_faq_items(self) -> list[dict] | None:
        """读取缓存的完整FAQ列表。"""
        data = self.get_data(FAQ_ITEMS_KEY)
        return data if isinstance(data, list) else None

    def set_faq_items(self, faq_items: list[dict]) -> bool:
        """缓存完整FAQ列表。"""
        return self.set_data(FAQ_ITEMS_KEY, faq_items)

    def get_faq_tokens(self) -> list[list[str]] | None:
        """读取缓存的FAQ分词结果。"""
        data = self.get_data(FAQ_TOKENS_KEY)
        return data if isinstance(data, list) else None

    def set_faq_tokens(self, tokenized_questions: list[list[str]]) -> bool:
        """缓存FAQ分词结果。"""
        return self.set_data(FAQ_TOKENS_KEY, tokenized_questions)

    def clear_faq_index_cache(self) -> int:
        """清理FAQ数据和分词缓存。"""
        return self.delete(FAQ_ITEMS_KEY, FAQ_TOKENS_KEY)

    def close(self) -> None:
        """关闭Redis客户端。"""
        try:
            self.client.close()
            logger.info("Redis连接已关闭")
        except redis.RedisError:
            logger.exception("Redis连接关闭失败")


if __name__ == "__main__":
    redis_client = RedisClient()

    try:
        redis_client.set_data(
            "campus_qa:test:json",
            {"message": "Redis测试成功"},
            expire_seconds=60,
        )
        print("JSON缓存：", redis_client.get_data("campus_qa:test:json"))

        redis_client.delete("campus_qa:test:json")
    finally:
        redis_client.close()
