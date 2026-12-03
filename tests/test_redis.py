from __future__ import annotations

from pathlib import Path
import sys


# 保证从 scripts 目录右键运行时，也能导入项目根目录下的 faq 和 base
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faq.redis_client import RedisClient


def main() -> None:
    # 创建Redis客户端的时会自动连接并执行ping
    client = RedisClient()

    try:
        # ==================== 测试普通JSON缓存 ====================
        test_key = "campus_qa:test:json"
        test_value = {"message": "Redis测试成功"}

        client.set_data(
            test_key,
            test_value,
            expire_seconds=60,
        )

        cached_value = client.get_data(test_key)
        print("JSON缓存：", cached_value)
        print("JSON缓存是否正确：", cached_value == test_value)

        # ==================== 清理测试数据 ====================
        client.delete(test_key)
        print("测试缓存已清理")
    finally:
        # 无论测试成功还是异常，都关闭Redis连接
        client.close()


if __name__ == "__main__":
    main()
