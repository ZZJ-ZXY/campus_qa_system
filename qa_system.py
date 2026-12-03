from __future__ import annotations

import re
import threading

from base.logger import logger
from faq.bm25_search import BM25Search
from rag.rag_service import RAGService


GREETING_RULES = [
    {
        "pattern": (
            r"^(你好|您好|嗨|哈喽|hello|hi)"
            r"(呀|啊|老师|同学|助手)?[!！。.?？\s]*$"
        ),
        "answer": (
            "你好！我是校园智答，可以咨询教务、奖助、"
            "就业、宿舍和校园卡相关事务。"
        ),
    },
    {
        "pattern": (
            r"^(你是谁|您是谁|你叫什么|你的名字|"
            r"你是什么助手|你是机器人吗)"
            r"[呀啊!！。.?？\s]*$"
        ),
        "answer": (
            "我是校园智答，基于 FAQ 与 RAG 的高校事务"
            "智能问答助手。"
        ),
    },
    {
        "pattern": (
            r"^(在吗|在不在|有人吗|你好在吗)"
            r"[呀啊!！。.?？\s]*$"
        ),
        "answer": "我在。请告诉我你想咨询的校园事务。",
    },
    {
        "pattern": r"^(谢谢|谢谢你|感谢|多谢)[!！。.?？\s]*$",
        "answer": "不客气。如还有其他校园事务，可以继续提问。",
    },
    {
        "pattern": r"^(再见|拜拜|回头见)[!！。.?？\s]*$",
        "answer": "再见，祝你学习顺利。",
    },
]


class IntegratedQASystem:
    """先查FAQ，未命中后自动进入RAG。"""

    def __init__(self) -> None:
        logger.info("开始初始化集成问答系统")
        self.faq_service = BM25Search()
        self.rag_service: RAGService | None = None
        self._rag_lock = threading.Lock()
        logger.info("集成问答系统初始化完成")

    @staticmethod
    def match_greeting(query: str) -> str | None:
        """匹配固定问候和自我介绍表达。"""
        normalized_query = query.strip().lower()

        for rule in GREETING_RULES:
            if re.fullmatch(
                rule["pattern"],
                normalized_query,
                flags=re.IGNORECASE,
            ):
                return rule["answer"]

        return None

    def _get_rag_service(self) -> RAGService:
        """首次需要RAG时再加载重型模型。"""
        if self.rag_service is not None:
            return self.rag_service

        with self._rag_lock:
            if self.rag_service is None:
                self.rag_service = RAGService()

        return self.rag_service

    def answer(
        self,
        query: str,
        source_filter: str | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        """执行FAQ优先、RAG兜底的问答。"""
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("用户问题不能为空")

        greeting_answer = self.match_greeting(cleaned_query)
        if greeting_answer is not None:
            logger.info(
                "集成路由：问候语拦截，query=%s",
                cleaned_query,
            )
            return {
                "route": "greeting",
                "answer": greeting_answer,
                "source": None,
                "score": None,
            }

        faq_result = self.faq_service.search(
            query=cleaned_query,
            source_filter=source_filter,
        )

        if faq_result["matched"]:
            logger.info(
                "集成路由：FAQ命中，query=%s",
                cleaned_query,
            )
            return {
                "route": "faq",
                "answer": faq_result["answer"],
                "source": faq_result["source"],
                "score": faq_result["score"],
                "faq_result": faq_result,
            }

        logger.info(
            "集成路由：FAQ未命中，进入RAG，query=%s",
            cleaned_query,
        )
        rag_result = self._get_rag_service().answer(
            query=cleaned_query,
            source_filter=source_filter,
            history=history,
        )
        rag_result["faq_score"] = faq_result["score"]
        return rag_result

    def stream_answer(
        self,
        query: str,
        source_filter: str | None = None,
        history: list[dict] | None = None,
    ):
        """按事件流式执行FAQ优先、RAG兜底问答。"""
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("用户问题不能为空")

        greeting_answer = self.match_greeting(cleaned_query)
        if greeting_answer is not None:
            for start in range(0, len(greeting_answer), 2):
                yield {
                    "type": "token",
                    "content": greeting_answer[start : start + 2],
                }

            yield {
                "type": "done",
                "route": "greeting",
                "answer": greeting_answer,
                "source": None,
                "score": None,
            }
            return

        faq_result = self.faq_service.search(
            query=cleaned_query,
            source_filter=source_filter,
        )

        if faq_result["matched"]:
            answer = str(faq_result["answer"])

            for start in range(0, len(answer), 2):
                yield {
                    "type": "token",
                    "content": answer[start : start + 2],
                }

            yield {
                "type": "done",
                "route": "faq",
                "answer": answer,
                "source": faq_result["source"],
                "score": faq_result["score"],
            }
            return

        yield from self._get_rag_service().stream_answer(
            query=cleaned_query,
            source_filter=source_filter,
            history=history,
        )

    def close(self) -> None:
        """关闭FAQ与RAG持有的连接。"""
        self.faq_service.close()

        if self.rag_service is not None:
            self.rag_service.close()

        logger.info("集成问答系统已关闭")
