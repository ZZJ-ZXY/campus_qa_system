from __future__ import annotations

from rank_bm25 import BM25Okapi

from base.logger import logger
from faq.mysql_client import MysqlClient
from faq.preprocess import normalize_question, tokenize
from faq.redis_client import RedisClient

class BM25Search:
    """从MySQL加载FAQ，并在内存中构建BM25索引。"""

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold
        # Redis需要长期保存，因为后续查询答案还会使用
        self.redis_client = RedisClient()
        # mysql中的问题列表
        self.faq_items: list[dict] = []
        # 存标准化问题
        self.normalized_questions: list[str] = []
        # 保存所有分词结果
        self.tokenized_questions: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        self.reload()

    def reload(self) -> None:
        """优先从Redis加载FAQ，缓存缺失时再读取MySQL。"""
        cached_items = self.redis_client.get_faq_items()
        cached_tokens = self.redis_client.get_faq_tokens()

        cache_valid = (
                cached_items is not None
                and cached_tokens is not None
                and len(cached_items) == len(cached_tokens)
        )

        if cache_valid:
            self.faq_items = cached_items
            self.tokenized_questions = cached_tokens

            logger.info(
                "Redis FAQ缓存命中，共%d条FAQ",
                len(self.faq_items),
            )
        else:
            logger.info("Redis FAQ缓存未命中，从MySQL加载")

            mysql_client = MysqlClient()

            try:
                self.faq_items = (
                    mysql_client.fetch_enabled_faq_items()
                )
            finally:
                mysql_client.close()

            self.tokenized_questions = [
                tokenize(item["question"])
                for item in self.faq_items
            ]

            self.redis_client.set_faq_items(self.faq_items)
            self.redis_client.set_faq_tokens(
                self.tokenized_questions
            )

            logger.info(
                "FAQ数据已写入Redis，共%d条",
                len(self.faq_items),
            )

        # 无论数据来自Redis还是MySQL，都按相同规则生成标准问题
        self.normalized_questions = [
            normalize_question(item["question"])
            for item in self.faq_items
        ]

        if not self.tokenized_questions:
            self.bm25 = None
            logger.warning("FAQ数据为空，BM25索引未构建")
            return

        self.bm25 = BM25Okapi(self.tokenized_questions)
        logger.info(
            "BM25索引构建完成，共%d条FAQ",
            len(self.faq_items),
        )
    # 这个方法是进行检索的
    def search(
        self,
        query: str,
        source_filter: str | None = None,
        threshold: float | None = None,
    ) -> dict:
        """根据业务分类检索最匹配的FAQ。"""
        # 标准化用户问题
        normalized_query = normalize_question(query)
        # 将用户的问题进行分词
        query_tokens = tokenize(normalized_query)
        # 阈值
        actual_threshold = (
            self.threshold if threshold is None else threshold
        )

        if not normalized_query or not query_tokens or self.bm25 is None:
            return self._no_match_result()

        eligible_indices = [
            index
            for index, item in enumerate(self.faq_items)
            if not source_filter or item["source"] == source_filter
        ]

        if not eligible_indices:
            logger.warning(
                "业务分类[%s]下没有可用FAQ",
                source_filter,
            )
            return self._no_match_result()

        raw_scores = self.bm25.get_scores(query_tokens)
        best_index = -1
        best_confidence = 0.0

        for index in eligible_indices:
            candidate_question = self.normalized_questions[index]
            candidate_tokens = self.tokenized_questions[index]

            if normalized_query == candidate_question:
                confidence = 1.0
            else:
                self_raw_score = self.bm25.get_scores(
                    candidate_tokens
                )[index]

                if self_raw_score > 1e-9:
                    bm25_ratio = (
                        float(raw_scores[index])
                        / float(self_raw_score)
                    )
                    bm25_ratio = max(0.0, min(1.0, bm25_ratio))
                else:
                    bm25_ratio = 0.0

                query_token_set = set(query_tokens)
                candidate_token_set = set(candidate_tokens)

                overlap_count = len(
                    query_token_set & candidate_token_set
                )
                token_coverage = (
                    overlap_count / len(query_token_set)
                    if query_token_set
                    else 0.0
                )

                confidence = (
                    0.8 * bm25_ratio
                    + 0.2 * token_coverage
                )

            if confidence > best_confidence:
                best_confidence = confidence
                best_index = index

        if best_index < 0:
            return self._no_match_result()

        best_item = self.faq_items[best_index]
        matched = best_confidence >= actual_threshold

        logger.info(
            "FAQ检索完成：score=%.3f, matched=%s, question=%s",
            best_confidence,
            matched,
            best_item["question"],
        )

        answer = best_item["answer"] if matched else None

        return {
            "matched": matched,
            "need_rag": not matched,
            "score": round(float(best_confidence), 4),
            "item": best_item if matched else None,
            "candidate_question": best_item["question"],
            "source": best_item["source"],
            "answer": answer,
        }

    @staticmethod
    def _no_match_result() -> dict:
        return {
            "matched": False,
            "need_rag": True,
            "score": 0.0,
            "item": None,
            "candidate_question": None,
            "source": None,
            "answer": None,
        }

    def close(self) -> None:
        """关闭BM25使用的Redis连接。"""
        self.redis_client.close()
