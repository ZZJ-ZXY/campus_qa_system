from __future__ import annotations

from base.logger import logger
from faq.mysql_client import MysqlClient


class ConversationStore:
    """保存和读取MySQL中的多轮会话历史。"""

    def save_conversation(
        self,
        session_id: str,
        question: str,
        answer: str,
        route: str,
        source: str | None = None,
        latency_ms: int | None = None,
    ) -> None:
        sql = """
            INSERT INTO conversations (
                session_id,
                source,
                question,
                answer,
                route,
                latency_ms
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        client = MysqlClient()

        try:
            with client.connection.cursor() as cursor:
                cursor.execute(
                    sql,
                    (
                        session_id,
                        source,
                        question,
                        answer,
                        route,
                        latency_ms,
                    ),
                )
        finally:
            client.close()

    def fetch_recent_history(
        self,
        session_id: str,
        limit: int = 5,
    ) -> list[dict]:
        sql = """
            SELECT question, answer
            FROM conversations
            WHERE session_id = %s
            ORDER BY created_at DESC
            LIMIT %s
        """
        client = MysqlClient()

        try:
            with client.connection.cursor() as cursor:
                cursor.execute(
                    sql,
                    (session_id, limit),
                )
                history = [
                    {
                        "question": row["question"],
                        "answer": row["answer"],
                    }
                    for row in cursor.fetchall()
                ]
        finally:
            client.close()

        return list(reversed(history))

    def fetch_session_messages(
        self,
        session_id: str,
        limit: int = 20,
    ) -> list[dict]:
        sql = """
            SELECT
                source,
                question,
                answer,
                route,
                created_at
            FROM conversations
            WHERE session_id = %s
            ORDER BY created_at DESC
            LIMIT %s
        """
        client = MysqlClient()

        try:
            with client.connection.cursor() as cursor:
                cursor.execute(
                    sql,
                    (session_id, limit),
                )
                messages = [
                    {
                        "source": row["source"],
                        "question": row["question"],
                        "answer": row["answer"],
                        "route": row["route"],
                        "created_at": row[
                            "created_at"
                        ].strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    for row in cursor.fetchall()
                ]
        finally:
            client.close()

        logger.info(
            "读取会话历史：session=%s, count=%d",
            session_id,
            len(messages),
        )
        messages = list(reversed(messages))

        for index, message in enumerate(
            messages,
            start=1,
        ):
            message["round_index"] = index

        return messages

    def get_session_count(self, session_id: str) -> int:
        client = MysqlClient()

        try:
            with client.connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM conversations
                    WHERE session_id = %s
                    """,
                    (session_id,),
                )
                row = cursor.fetchone()
                return int(row["total"]) if row else 0
        finally:
            client.close()

    def fetch_sessions(
        self,
        limit: int = 50,
    ) -> list[dict]:
        """读取最近会话列表和最后一条问题。"""
        sql = """
            SELECT
                c.session_id,
                COUNT(*) AS round_count,
                MAX(c.created_at) AS last_time,
                (
                    SELECT c2.question
                    FROM conversations AS c2
                    WHERE c2.session_id = c.session_id
                    ORDER BY c2.created_at ASC
                    LIMIT 1
                ) AS first_question
            FROM conversations AS c
            GROUP BY c.session_id
            ORDER BY last_time DESC
            LIMIT %s
        """
        client = MysqlClient()

        try:
            with client.connection.cursor() as cursor:
                cursor.execute(sql, (limit,))
                return [
                    {
                        "session_id": row["session_id"],
                        "first_question": row["first_question"],
                        "round_count": int(row["round_count"]),
                        "last_time": row["last_time"].strftime(
                            "%m-%d %H:%M"
                        ),
                    }
                    for row in cursor.fetchall()
                ]
        finally:
            client.close()
