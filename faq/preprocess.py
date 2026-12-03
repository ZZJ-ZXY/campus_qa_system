import re

import jieba


_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def normalize_question(text: str) -> str:
    """统一问题格式，便于精确匹配和缓存。"""
    if not isinstance(text, str):
        return ""

    normalized = text.strip().lower()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    normalized = normalized.strip("。！？?!.,，；;：:")
    return normalized


def tokenize(text: str) -> list[str]:
    """使用 jieba 分词，并去掉纯标点。"""
    normalized = normalize_question(text)
    if not normalized:
        return []

    tokens = []
    for token in jieba.lcut(normalized):
        token = token.strip()
        if token and not _PUNCTUATION_RE.fullmatch(token):
            tokens.append(token)

    return tokens