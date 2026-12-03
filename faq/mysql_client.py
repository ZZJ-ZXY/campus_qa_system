from __future__ import annotations

import pymysql
from pymysql.cursors import DictCursor

from base.config import config
from base.logger import logger


class MysqlClient:
    """负责访问 campus_qa 中的 FAQ 和会话数据。"""

    def __init__(self) -> None:
        try:
            self.connection = pymysql.connect(
                host=config.MYSQL_HOST,
                port=config.MYSQL_PORT,
                user=config.MYSQL_USER,
                password=config.MYSQL_PASSWORD,
                database=config.MYSQL_DATABASE,
                charset=config.MYSQL_CHARSET,
                cursorclass=DictCursor,
                autocommit=True,
                connect_timeout=5,
            )
            logger.info(
                "MySQL连接成功：%s/%s",
                config.MYSQL_HOST,
                config.MYSQL_DATABASE,
            )
        except pymysql.MySQLError:
            logger.exception("MySQL连接失败")
            raise

    def ping(self) -> None:
        """检查数据库连接是否仍然有效。"""
        try:
            self.connection.ping(reconnect=True)
        except pymysql.MySQLError:
            logger.exception("MySQL连接检查失败")
            raise

    def count_enabled_faq_items(self) -> int:
        """统计当前启用的 FAQ 数量。"""
        sql = """
            SELECT COUNT(*) AS total
            FROM faq_items
            WHERE is_enabled = 1
        """

        with self.connection.cursor() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()
            return int(row["total"]) if row else 0

    def fetch_enabled_faq_items(
        self,
        source: str | None = None,
    ) -> list[dict]:
        """读取所有启用的 FAQ，可按业务分类过滤。"""
        sql = """
            SELECT
                id,
                source,
                question,
                answer,
                keywords
            FROM faq_items
            WHERE is_enabled = 1
        """
        params: list[str] = []

        if source:
            sql += " AND source = %s"
            params.append(source)

        sql += " ORDER BY id ASC"

        with self.connection.cursor() as cursor:
            cursor.execute(sql, params)
            return list(cursor.fetchall())

    def close(self) -> None:
        """关闭数据库连接。"""
        try:
            if self.connection.open:
                self.connection.close()
                logger.info("MySQL连接已关闭")
        except pymysql.MySQLError:
            logger.exception("MySQL连接关闭失败")


if __name__ == "__main__":
    client = MysqlClient()

    try:
        client.ping()

        total = client.count_enabled_faq_items()
        print(f"当前启用的 FAQ 数量：{total}")

        faq_items = client.fetch_enabled_faq_items()
        print(f"实际读取到：{len(faq_items)} 条 FAQ")

        # 只显示前三条，避免终端输出太长
        for item in faq_items[:3]:
            print(
                f"[{item['source']}] "
                f"{item['question']}"
            )
    finally:
        client.close()
