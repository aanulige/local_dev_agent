from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import json


MAX_TOOL_OUTPUT_CHARS = 6000


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]
    requires_approval: bool = False


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]

    def execute(self, name: str, raw_arguments: str) -> str:
        if name not in self._tools:
            return f"Error: unknown tool '{name}'."

        spec = self._tools[name]
        try:
            args = json.loads(raw_arguments) if raw_arguments else {}
            if not isinstance(args, dict):
                return "Error: tool arguments must be a JSON object."
        except json.JSONDecodeError as e:
            return f"Error: invalid JSON arguments for '{name}': {e}"

        if spec.requires_approval:
            preview = json.dumps(args, ensure_ascii=False)
            if len(preview) > 300:
                preview = preview[:300] + "... (truncated)"
            print(f"\n[APPROVAL REQUIRED] Tool: {name}")
            print(f"  Args: {preview}")
            answer = input("  允许执行该高危/写入操作吗? [y/N]: ").strip().lower()
            if answer not in ("y", "yes"):
                return f"Denied by user: tool '{name}' was not executed."

        try:
            output = spec.handler(args)
        except Exception as e:
            return f"Error executing '{name}': {type(e).__name__}: {e}"

        if len(output) > MAX_TOOL_OUTPUT_CHARS:
            output = output[:MAX_TOOL_OUTPUT_CHARS] + "\n... [output truncated]"
        return output


def _safe_resolve(workspace_root: Path, rel_path: str) -> Path:
    root = workspace_root.resolve()
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path '{rel_path}' escapes workspace root.")
    return target


def register_builtin_fs_tools(registry: ToolRegistry, workspace_root: Path) -> None:
    def list_files(args: dict[str, Any]) -> str:
        rel = args.get("path", ".")
        target = _safe_resolve(workspace_root, rel)
        if not target.exists():
            return f"Path not found: {rel}"
        items = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return "\n".join(items) if items else "(empty directory)"

    def read_file(args: dict[str, Any]) -> str:
        rel = args["path"]
        start = max(1, int(args.get("start_line", 1)))
        end = max(start, int(args.get("end_line", start + 199)))
        target = _safe_resolve(workspace_root, rel)
        if not target.is_file():
            return f"File not found: {rel}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        sliced = lines[start - 1 : end]
        numbered = [f"{i}: {line}" for i, line in enumerate(sliced, start=start)]
        return "\n".join(numbered)

    def write_file(args: dict[str, Any]) -> str:
        rel = args["path"]
        content = args["content"]
        target = _safe_resolve(workspace_root, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} chars to {rel}"

    registry.register(
        ToolSpec(
            name="list_files",
            description="List files and subdirectories in a workspace directory.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path, default '.'"}
                },
            },
            handler=list_files,
            requires_approval=False,
        )
    )
    registry.register(
        ToolSpec(
            name="read_file",
            description="Read lines from a text file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based end line (inclusive)"},
                },
                "required": ["path"],
            },
            handler=read_file,
            requires_approval=False,
        )
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Create or overwrite a file inside the workspace. Requires user approval.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            requires_approval=True,
        )
    )