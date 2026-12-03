from __future__ import annotations

from base.config import config
from base.logger import logger
from rag.context_builder import build_rag_context
from rag.embedding_service import EmbeddingService
from rag.llm_factory import create_chat_model
from rag.milvus_client import (
    connect_milvus,
    ensure_milvus_database,
)
from rag.milvus_search import hybrid_search_milvus
from rag.parent_document import (
    convert_hits_to_parent_documents,
)
from rag.prompt_builder import (
    build_general_prompt,
    build_rag_prompt,
)
from rag.query_classifier import (
    GENERAL_INTENT,
    QueryClassifier,
)
from rag.rerank_service import RerankService
from rag.strategy_selector import StrategySelector


class RAGService:
    """完成意图识别、策略检索、重排和答案生成。"""

    def __init__(self) -> None:
        logger.info("开始初始化RAG服务")

        self.intent_classifier = QueryClassifier()
        self.embedding_service = EmbeddingService()
        self.rerank_service = RerankService()
        self.strategy_llm = create_chat_model(temperature=0.0)
        self.answer_llm = create_chat_model(temperature=0.1)
        self.strategy_selector = StrategySelector(self.strategy_llm)

        self.milvus_client = connect_milvus()
        ensure_milvus_database(self.milvus_client)

        if not self.milvus_client.has_collection(
            config.MILVUS_COLLECTION_NAME
        ):
            raise RuntimeError(
                f"Milvus集合不存在：{config.MILVUS_COLLECTION_NAME}"
            )

        logger.info("RAG服务初始化完成")

    def answer(
        self,
        query: str,
        source_filter: str | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        """执行完整RAG问答。"""
        prepared = self._prepare_response(
            query=query,
            source_filter=source_filter,
            history=history,
        )
        prompt = prepared["prompt"]
        answer = prepared["answer"]

        if prompt is not None:
            answer = self._invoke_llm(prompt)

        return {
            "route": prepared["route"],
            "intent": prepared["intent"],
            "intent_confidence": prepared["intent_confidence"],
            "strategy": prepared["strategy"],
            "retrieval_queries": prepared["retrieval_queries"],
            "sources": prepared["sources"],
            "answer": answer or "",
        }

    def stream_answer(
        self,
        query: str,
        source_filter: str | None = None,
        history: list[dict] | None = None,
    ):
        """按token流式生成RAG回答。"""
        prepared = self._prepare_response(
            query=query,
            source_filter=source_filter,
            history=history,
        )
        prompt = prepared["prompt"]
        generated_parts: list[str] = []
        chunk_count = 0

        if prompt is None:
            fixed_answer = prepared["answer"] or ""
            for start in range(0, len(fixed_answer), 4):
                content = fixed_answer[start : start + 4]
                generated_parts.append(content)
                chunk_count += 1
                yield {
                    "type": "token",
                    "content": content,
                }
        else:
            try:
                for chunk in self.answer_llm.stream(prompt):
                    content = self._chunk_text(chunk)
                    if not content:
                        continue

                    generated_parts.append(content)
                    chunk_count += 1
                    yield {
                        "type": "token",
                        "content": content,
                    }
            except Exception:
                logger.exception("大模型流式回答失败")
                raise

        generated_answer = "".join(generated_parts)
        logger.info(
            "RAG流式回答完成：chunks=%d, chars=%d",
            chunk_count,
            len(generated_answer),
        )

        yield {
            "type": "done",
            "route": prepared["route"],
            "intent": prepared["intent"],
            "intent_confidence": prepared["intent_confidence"],
            "strategy": prepared["strategy"],
            "retrieval_queries": prepared["retrieval_queries"],
            "sources": prepared["sources"],
            "answer": generated_answer,
        }

    def _prepare_response(
        self,
        query: str,
        source_filter: str | None,
        history: list[dict] | None,
    ) -> dict:
        """完成检索和Prompt构建，不执行最终生成。"""
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("用户问题不能为空")

        history = history or []
        intent_result = self.intent_classifier.predict_intent(
            cleaned_query
        )
        intent = str(intent_result["intent"])

        if intent == GENERAL_INTENT:
            prompt = build_general_prompt(
                query=cleaned_query,
                history=history,
            )

            return {
                "route": "general",
                "intent": intent,
                "intent_confidence": intent_result["confidence"],
                "strategy": None,
                "retrieval_queries": [],
                "sources": [],
                "prompt": prompt,
                "answer": None,
            }

        strategy = self.strategy_selector.select_strategy(
            cleaned_query
        )
        retrieval_queries = (
            self.strategy_selector.build_retrieval_queries(
                query=cleaned_query,
                strategy=strategy,
            )
        )
        parent_documents = self._retrieve_documents(
            retrieval_queries=retrieval_queries,
            source_filter=source_filter,
        )

        if not parent_documents:
            answer = (
                "信息不足，未在校园知识库中检索到相关内容，"
                "请联系学校相关部门确认。"
            )
            logger.warning(
                "RAG未检索到父块：query=%s, source=%s",
                cleaned_query,
                source_filter,
            )
            return {
                "route": "professional",
                "intent": intent,
                "intent_confidence": intent_result["confidence"],
                "strategy": strategy,
                "retrieval_queries": retrieval_queries,
                "sources": [],
                "prompt": None,
                "answer": answer,
            }

        reranked_documents = (
            self.rerank_service.rerank_documents(
                query=cleaned_query,
                documents=parent_documents,
                top_k=config.CANDIDATE_M,
            )
        )
        relevant_documents = [
            document
            for document in reranked_documents
            if float(
                document.metadata.get("rerank_score", 0.0)
            )
            >= config.RERANK_SCORE_THRESHOLD
        ]

        if not relevant_documents:
            logger.warning(
                "RAG候选均低于重排序阈值：query=%s, threshold=%.3f",
                cleaned_query,
                config.RERANK_SCORE_THRESHOLD,
            )
            return {
                "route": "professional",
                "intent": intent,
                "intent_confidence": intent_result["confidence"],
                "strategy": strategy,
                "retrieval_queries": retrieval_queries,
                "sources": [],
                "prompt": None,
                "answer": (
                    "信息不足，未在校园知识库中检索到足够相关的"
                    "内容，请联系学校相关部门确认。"
                ),
            }

        context = build_rag_context(relevant_documents)
        prompt = build_rag_prompt(
            query=cleaned_query,
            context=context,
            history=history,
        )
        sources = self._collect_sources(relevant_documents)

        return {
            "route": "professional",
            "intent": intent,
            "intent_confidence": intent_result["confidence"],
            "strategy": strategy,
            "retrieval_queries": retrieval_queries,
            "sources": sources,
            "prompt": prompt,
            "answer": None,
        }

    def _retrieve_documents(
        self,
        retrieval_queries: list[str],
        source_filter: str | None,
    ) -> list:
        all_hits = []

        for retrieval_query in retrieval_queries:
            query_embedding = (
                self.embedding_service.embed_texts(
                    [retrieval_query]
                )
            )
            hits = hybrid_search_milvus(
                client=self.milvus_client,
                query_embedding=query_embedding,
                source_filter=source_filter,
                limit=config.RETRIEVAL_K,
            )
            all_hits.extend(hits)

        return convert_hits_to_parent_documents(all_hits)

    def _invoke_llm(self, prompt: str) -> str:
        try:
            response = self.answer_llm.invoke(prompt)
        except Exception:
            logger.exception("大模型回答调用失败")
            raise

        return self._chunk_text(response).strip()

    @staticmethod
    def _chunk_text(chunk: object) -> str:
        """兼容字符串和LangChain内容块。"""
        content = getattr(chunk, "content", chunk)

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        text_parts.append(str(text))
                else:
                    text_parts.append(str(item))
            return "".join(text_parts)

        return str(content)

    @staticmethod
    def _collect_sources(documents: list) -> list[dict]:
        sources: dict[str, dict] = {}

        for document in documents:
            source = document.metadata.get("source", "unknown")
            file_name = document.metadata.get(
                "file_name",
                "unknown",
            )
            source_key = f"{source}:{file_name}"

            if source_key not in sources:
                sources[source_key] = {
                    "source": source,
                    "file_name": file_name,
                    "rerank_score": document.metadata.get(
                        "rerank_score"
                    ),
                }

        return list(sources.values())

    def close(self) -> None:
        """关闭RAG服务持有的外部连接。"""
        self.milvus_client.close()
        logger.info("RAG服务已关闭")
