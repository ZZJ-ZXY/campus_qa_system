from __future__ import annotations

def _build_history_text(history: list[dict] | None) -> str:
    if not history:
        return "无"

    lines: list[str] = []
    for item in history:
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if question:
            lines.append(f"用户：{question}")
        if answer:
            lines.append(f"助手：{answer}")

    return "\n".join(lines) if lines else "无"


def build_rag_prompt(
    query: str,
    context: str,
    history: list[dict] | None = None,
) -> str:
    """根据用户问题和检索上下文构建RAG提示词。"""
    cleaned_query = query.strip()
    cleaned_context = context.strip()

    if not cleaned_query:
        raise ValueError("用户问题不能为空")

    if not cleaned_context:
        cleaned_context = "未检索到相关校园资料"

    prompt = f"""
你是“校园智答”的校园事务智能助手。

你的任务是依据检索到的校园资料回答用户问题。

回答规则：
1. 优先根据“参考资料”回答。
2. 不得编造资料中没有的收费、期限、地点或政策。
3. 如果资料不足以回答，请明确说明信息不足，并建议联系学校相关部门。
4. 回答清晰简洁，可以使用列表。
5. 不要输出参考文件名、参考文件列表、引用编号或来源说明。
6. 不要使用“根据参考资料”“根据提供的文档”等机械开头，直接回答问题。
7. 不要声称自己执行了缴费、报名、审批等真实业务操作。

最近对话历史：
{_build_history_text(history)}

参考资料：
{cleaned_context}

用户问题：
{cleaned_query}

请根据以上资料回答问题：
""".strip()

    return prompt


def build_general_prompt(
    query: str,
    history: list[dict] | None = None,
) -> str:
    """构建无需校园知识库的通用问题提示词。"""
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError("用户问题不能为空")

    prompt = f"""
你是“校园智答”的校园事务智能助手。

当前问题属于通用知识咨询，不需要检索校园知识库。
请清晰、准确、简洁地回答。
如果问题涉及具体学校政策、收费、期限或办理要求，
应提醒用户选择对应业务分类并以学校官方资料为准。
不要声称自己执行了缴费、报名、审批等真实业务操作。

最近对话历史：
{_build_history_text(history)}

用户问题：
{cleaned_query}

回答：
""".strip()

    return prompt
