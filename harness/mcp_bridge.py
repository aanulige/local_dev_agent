from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextlib import AsyncExitStack
import json
from pathlib import Path
import threading
from typing import Any

from mcp import Client, StdioServerParameters
from harness.tools import ToolRegistry, ToolSpec


class MCPBridge:
    """将异步 MCP Client 桥接到同步 ToolRegistry 的轻量适配器。"""

    def __init__(self, call_timeout: float = 60.0) -> None:
        self._call_timeout = call_timeout
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

        self._clients: dict[str, Client] = {}
        self._approval_rules: dict[str, set[str]] = {}
        self._stop_event: asyncio.Event | None = None
        self._lifecycle_future: Future[Any] | None = None

    def _run(self, coro: Any, timeout: float | None = None) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout or self._call_timeout)

    async def _lifecycle(
        self,
        servers_cfg: dict[str, dict[str, Any]],
        ready: Future[list[str]],
    ) -> None:
        """单个 Owner Task 负责所有 MCP Client 的进入与退出，满足 anyio 同 Task 约束。"""
        self._stop_event = asyncio.Event()
        try:
            async with AsyncExitStack() as stack:
                for server_name, cfg in servers_cfg.items():
                    if "url" in cfg:
                        target: Any = cfg["url"]
                    else:
                        target = StdioServerParameters(
                            command=cfg["command"],
                            args=cfg.get("args", []),
                            env=cfg.get("env"),
                        )

                    client = await stack.enter_async_context(
                        Client(target, read_timeout_seconds=self._call_timeout)
                    )
                    self._clients[server_name] = client
                    self._approval_rules[server_name] = set(
                        cfg.get("requires_approval", [])
                    )

                ready.set_result(list(self._clients.keys()))
                await self._stop_event.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                raise
        finally:
            self._clients.clear()

    def connect_from_config(self, config_path: Path) -> list[str]:
        """读取 mcp_servers.json 并连接所有已配置的 MCP Server。"""
        if not config_path.is_file():
            return []

        raw = json.loads(config_path.read_text(encoding="utf-8"))
        servers_cfg = raw.get("mcpServers", {})
        if not servers_cfg:
            return []

        ready: Future[list[str]] = Future()
        self._lifecycle_future = asyncio.run_coroutine_threadsafe(
            self._lifecycle(servers_cfg, ready), self._loop
        )
        return ready.result(timeout=self._call_timeout)

    def register_tools(self, registry: ToolRegistry) -> list[str]:
        """拉取所有已连接 Server 的工具并注册到 ToolRegistry。"""
        registered: list[str] = []

        for server_name, client in self._clients.items():
            result = self._run(client.list_tools())
            approval_set = self._approval_rules.get(server_name, set())

            for tool in result.tools:
                namespaced = f"mcp__{server_name}__{tool.name}"
                needs_approval = "*" in approval_set or tool.name in approval_set
                schema = tool.input_schema or {"type": "object", "properties": {}}

                def _make_handler(c: Client, orig_name: str):
                    def _handler(args: dict[str, Any]) -> str:
                        call_res = self._run(c.call_tool(orig_name, args))
                        return _format_call_result(call_res)

                    return _handler

                registry.register(
                    ToolSpec(
                        name=namespaced,
                        description=f"[MCP:{server_name}] {tool.description or tool.name}",
                        parameters=schema,
                        handler=_make_handler(client, tool.name),
                        requires_approval=needs_approval,
                    )
                )
                registered.append(namespaced)

        return registered

    def close(self) -> None:
        """通知 Owner Task 优雅退出所有 MCP 会话，再关闭事件循环。"""
        if self._stop_event is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._lifecycle_future is not None:
            try:
                self._lifecycle_future.result(timeout=15.0)
            finally:
                self._lifecycle_future = None
                self._stop_event = None

        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
        if not self._loop.is_closed():
            self._loop.close()

    def __enter__(self) -> MCPBridge:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def _format_call_result(result: Any) -> str:
    """将 MCP CallToolResult 统一转换成字符串供 LLM 消费。"""
    parts: list[str] = []
    for block in result.content:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        elif hasattr(block, "model_dump_json"):
            parts.append(block.model_dump_json())
        else:
            parts.append(str(block))

    if not parts and getattr(result, "structured_content", None) is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))

    output = "\n".join(parts) if parts else "(empty MCP tool output)"
    if getattr(result, "is_error", False):
        return f"[MCP Error] {output}"
    return output