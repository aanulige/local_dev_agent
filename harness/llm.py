from dataclasses import dataclass
from typing import Any
from openai import OpenAI


@dataclass
class LLMConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "local-mlx"
    model: str = "mlx-community/Qwen3.5-9B-4bit"
    temperature: float = 0.2
    max_tokens: int = 2048


class LocalLLM:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self.client = OpenAI(
            base_url=self.config.base_url,
            api_key=self.config.api_key,
        )

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None):
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        return self.client.chat.completions.create(**kwargs)

    def summarize(self, transcript: str, system_prompt: str) -> str:
        """不带 tools schema 的轻量摘要调用，快速压缩历史消息。"""
        resp = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": transcript},
            ],
            temperature=0.1,
            max_tokens=512,
        )
        return (resp.choices[0].message.content or "").strip()

    @staticmethod
    def prompt_tokens(response: Any) -> int:
        usage = getattr(response, "usage", None)
        return int(getattr(usage, "prompt_tokens", 0) or 0)

    @staticmethod
    def usage_summary(response: Any) -> str:
        usage = getattr(response, "usage", None)
        if not usage:
            return "usage=N/A"
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) if details else 0
        return (
            f"prompt={usage.prompt_tokens} (cached={cached}), "
            f"completion={usage.completion_tokens}, total={usage.total_tokens}"
        )