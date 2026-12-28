from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable


SUMMARY_SYSTEM_PROMPT = """You are a conversation compactor for a software engineering agent.
Summarize the older conversation history concisely so the agent can continue seamlessly.
Preserve:
1. User's original goal and constraints.
2. Key facts discovered (file paths, APIs, error messages, doc findings).
3. Concrete changes already made and verification results (build/test status).
4. Unresolved issues or next steps.
Be factual, compact (under 350 words), and use bullet points."""


@dataclass
class CompactionConfig:
    trigger_tokens: int = 12000       # 超过该 prompt_tokens 才触发自动压缩（保住前缀缓存）
    keep_recent_blocks: int = 4       # 压缩时完整保留最近 N 个原子交互块
    max_source_chars: int = 16000     # 喂给摘要模型的最大字符数，防摘要本身爆内存


def group_atomic_blocks(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """将 system 之后的消息按原子块分组，确保 assistant(tool_calls) 与其 tool 结果不被拆散。"""
    blocks: list[list[dict[str, Any]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            block = [msg]
            i += 1
            while i < n and messages[i].get("role") == "tool":
                block.append(messages[i])
                i += 1
            blocks.append(block)
        else:
            blocks.append([msg])
            i += 1
    return blocks


def _serialize_blocks(blocks: list[list[dict[str, Any]]], max_chars: int) -> str:
    """将待压缩的旧消息块拼成纯文本，供摘要器提炼。"""
    lines: list[str] = []
    for block in blocks:
        for msg in block:
            role = msg.get("role", "unknown").upper()
            content = (msg.get("content") or "").strip()
            if msg.get("tool_calls"):
                calls = ", ".join(
                    f"{tc['function']['name']}({tc['function']['arguments'][:120]})"
                    for tc in msg["tool_calls"]
                )
                lines.append(f"[{role} TOOL_CALLS] {calls}")
                if content:
                    lines.append(f"[{role}] {content[:400]}")
            elif role == "TOOL":
                lines.append(f"[TOOL RESULT] {content[:500]}")
            else:
                lines.append(f"[{role}] {content[:800]}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... [older content truncated before summarization]"
    return text


def compact_messages(
    messages: list[dict[str, Any]],
    summarizer: Callable[[str], str],
    config: CompactionConfig | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """压缩 messages（保留 messages[0] system 与最近 keep_recent_blocks 个原子块）。

    返回: (压缩后的新 messages, 被压缩掉的旧消息条数)
    """
    cfg = config or CompactionConfig()
    if len(messages) <= 1:
        return messages, 0

    system_msg = messages[0]
    body = messages[1:]
    blocks = group_atomic_blocks(body)

    if len(blocks) <= cfg.keep_recent_blocks:
        return messages, 0

    old_blocks = blocks[: -cfg.keep_recent_blocks]
    recent_blocks = blocks[-cfg.keep_recent_blocks :]

    old_msg_count = sum(len(b) for b in old_blocks)
    transcript = _serialize_blocks(old_blocks, max_chars=cfg.max_source_chars)

    try:
        summary_text = summarizer(transcript).strip()
    except Exception as exc:
        summary_text = (
            f"[Fallback digest due to summarizer error: {type(exc).__name__}]\n"
            + transcript[:1500]
        )

    summary_msg: dict[str, Any] = {
        "role": "user",
        "content": (
            "[Compacted Conversation Summary — earlier turns condensed to save context]\n"
            f"{summary_text}"
        ),
    }

    new_messages: list[dict[str, Any]] = [system_msg, summary_msg]
    for block in recent_blocks:
        new_messages.extend(block)

    return new_messages, old_msg_count