from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel

from base.logger import logger


DIRECT_RETRIEVAL = "直接检索"
QUERY_EXPANSION = "查询扩写"
SUBQUERY_DECOMPOSITION = "子查询拆分"
QUERY_SIMPLIFICATION = "查询简化"

RETRIEVAL_STRATEGIES = {
    DIRECT_RETRIEVAL,
    QUERY_EXPANSION,
    SUBQUERY_DECOMPOSITION,
    QUERY_SIMPLIFICATION,
}


class StrategySelector:
    """使用大模型选择检索策略并生成检索问题。"""

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def select_strategy(self, query: str) -> str:
        """从四种检索策略中选择一种。"""
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("用户问题不能为空")

        prompt = f"""
你是校园RAG检索策略选择器。
请从以下四种策略中选出最适合用户问题的一种：

1. 直接检索
适用于意图明确、可以直接用原问题检索的问题。

2. 查询扩写
适用于用户表述过于简单或含糊，需要补充同义词和相关信息的问题。

3. 子查询拆分
适用于包含多个实体、多个方面或比较关系的问题。

4. 查询简化
适用于问题包含大量背景信息，需要提取核心检索意图的问题。

用户问题：
{cleaned_query}

只能返回以下四个名称之一，不要解释：
直接检索
查询扩写
子查询拆分
查询简化
""".strip()

        try:
            response = self.llm.invoke(prompt)
            content = self._response_text(response)
        except Exception:
            logger.exception("检索策略选择调用失败")
            return DIRECT_RETRIEVAL

        for strategy in (
            SUBQUERY_DECOMPOSITION,
            QUERY_EXPANSION,
            QUERY_SIMPLIFICATION,
            DIRECT_RETRIEVAL,
        ):
            if strategy in content:
                logger.info(
                    "检索策略选择完成：strategy=%s, query=%s",
                    strategy,
                    cleaned_query,
                )
                return strategy

        logger.warning(
            "策略输出无法识别，降级为直接检索：%s",
            content,
        )
        return DIRECT_RETRIEVAL

    def build_retrieval_queries(
        self,
        query: str,
        strategy: str,
    ) -> list[str]:
        """根据策略生成用于Milvus检索的问题列表。"""
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("用户问题不能为空")

        if strategy not in RETRIEVAL_STRATEGIES:
            raise ValueError(f"未知检索策略：{strategy}")

        if strategy == DIRECT_RETRIEVAL:
            return [cleaned_query]

        prompts = {
            QUERY_EXPANSION: f"""
请对下面的校园问题做检索查询扩写。
保留原意，补充可能的同义表达、业务术语和相关关键词。
每行输出一条可用于知识库检索的完整查询，最多3条。
不要编号，不要解释。

原问题：{cleaned_query}
""",
            SUBQUERY_DECOMPOSITION: f"""
请把下面的复杂校园问题拆成多个独立、简短、可分别检索的子问题。
每行输出一条子问题，最多4条。
不要编号，不要解释。

原问题：{cleaned_query}
""",
            QUERY_SIMPLIFICATION: f"""
请去除下面校园问题中的背景描述和非关键信息，提取一个最核心的检索问题。
只输出一行简化后的问题，不要解释。

原问题：{cleaned_query}
""",
        }

        try:
            response = self.llm.invoke(prompts[strategy].strip())
            generated_text = self._response_text(response)
        except Exception:
            logger.exception(
                "检索问题改写失败，strategy=%s",
                strategy,
            )
            return [cleaned_query]

        generated_queries = self._parse_query_lines(
            generated_text
        )
        unique_queries = [cleaned_query]

        for generated_query in generated_queries:
            if generated_query not in unique_queries:
                unique_queries.append(generated_query)

        if len(unique_queries) > 4:
            unique_queries = unique_queries[:4]

        logger.info(
            "检索问题生成完成：strategy=%s, queries=%s",
            strategy,
            unique_queries,
        )
        return unique_queries

    @staticmethod
    def _response_text(response: object) -> str:
        content = getattr(response, "content", response)

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        text_parts.append(str(text))
            return "".join(text_parts).strip()

        return str(content).strip()

    @staticmethod
    def _parse_query_lines(text: str) -> list[str]:
        queries: list[str] = []

        for line in text.splitlines():
            cleaned_line = re.sub(
                r"^\s*(?:[-*]|\d+[.、)])\s*",
                "",
                line,
            ).strip()

            if cleaned_line:
                queries.append(cleaned_line)

        return queries
