from __future__ import annotations

from langchain_openai import ChatOpenAI

from base.config import config
from base.logger import logger


def create_chat_model(
    temperature: float = 0.1,
) -> ChatOpenAI:
    """创建带项目API Key和Base URL的聊天模型。"""
    api_key = config.LLM_API_KEY.strip()

    if not api_key:
        raise ValueError(
            "未配置DEEPSEEK_API_KEY，无法创建大模型客户端"
        )

    try:
        model = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=api_key,
            base_url=config.LLM_BASE_URL,
            temperature=temperature,
            timeout=90,
            max_retries=2,
        )
    except Exception:
        logger.exception(
            "大模型客户端初始化失败：model=%s, base_url=%s",
            config.LLM_MODEL,
            config.LLM_BASE_URL,
        )
        raise

    logger.info(
        "大模型客户端初始化完成：%s",
        config.LLM_MODEL,
    )
    return model
