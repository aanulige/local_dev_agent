from typing import Any
from harness.llm import LocalLLM
from harness.tools import ToolRegistry
from harness.compaction import (
    CompactionConfig,
    SUMMARY_SYSTEM_PROMPT,
    compact_messages,
)


class AgentLoop:
    def __init__(
        self,
        llm: LocalLLM,
        registry: ToolRegistry,
        system_prompt: str,
        max_steps: int = 10,
        compaction: CompactionConfig | None = None,
    ):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        self.compaction = compaction or CompactionConfig()
        self.last_prompt_tokens: int = 0
        self.compaction_count: int = 0
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]

    def compact(self, force: bool = False) -> tuple[bool, int]:
        """当超过高水位（或手动 force=True）时，一次性压缩旧消息块。"""
        if not force and self.last_prompt_tokens < self.compaction.trigger_tokens:
            return False, 0

        new_messages, dropped = compact_messages(
            self.messages,
            summarizer=lambda text: self.llm.summarize(text, SUMMARY_SYSTEM_PROMPT),
            config=self.compaction,
        )
        if dropped == 0:
            return False, 0

        before_len = len(self.messages)
        self.messages = new_messages
        self.compaction_count += 1
        prev_tokens = self.last_prompt_tokens
        self.last_prompt_tokens = 0
        reason = "manual" if force else f"prompt_tokens={prev_tokens} >= {self.compaction.trigger_tokens}"
        print(
            f"\n[Compaction #{self.compaction_count} | {reason}] "
            f"Condensed {dropped} older messages ({before_len} -> {len(self.messages)} msgs)."
        )
        return True, dropped

    def status_summary(self) -> str:
        return (
            f"messages={len(self.messages)}, "
            f"last_prompt_tokens={self.last_prompt_tokens}/{self.compaction.trigger_tokens}, "
            f"compactions={self.compaction_count}"
        )

    def run(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        tools = self.registry.openai_schemas()

        for step in range(1, self.max_steps + 1):
            self.compact(force=False)

            resp = self.llm.chat(self.messages, tools=tools)
            self.last_prompt_tokens = self.llm.prompt_tokens(resp)
            print(f"\n[Step {step} | {self.llm.usage_summary(resp)}]")

            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)

            if tool_calls:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                self.messages.append(assistant_msg)

                for tc in tool_calls:
                    name = tc.function.name
                    raw_args = tc.function.arguments
                    print(f"  -> Tool Call: {name}({raw_args})")
                    result = self.registry.execute(name, raw_args)
                    preview = result.replace("\n", " ")[:140]
                    print(f"  <- Tool Result: {preview}")
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        }
                    )
                continue

            final_text = (msg.content or "").strip()
            self.messages.append({"role": "assistant", "content": final_text})
            return final_text

        return f"[Stopped] Reached max_steps={self.max_steps} without a final answer."