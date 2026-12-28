from dataclasses import dataclass
from pathlib import Path
from typing import Any
from harness.tools import ToolRegistry, ToolSpec


@dataclass
class SkillMeta:
    name: str
    description: str
    path: Path


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, str] = {}
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
        if ":" in lines[i]:
            k, v = lines[i].split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    if end_idx is None:
        return {}, text
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


class SkillManager:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self._skills: dict[str, SkillMeta] = {}
        self.refresh()

    def refresh(self) -> None:
        self._skills.clear()
        if not self.skills_dir.exists():
            return
        for skill_file in sorted(self.skills_dir.glob("*/SKILL.md")):
            meta, _ = _parse_frontmatter(skill_file.read_text(encoding="utf-8"))
            name = meta.get("name") or skill_file.parent.name
            desc = meta.get("description") or "No description."
            self._skills[name] = SkillMeta(name=name, description=desc, path=skill_file)

    def catalog_prompt(self) -> str:
        if not self._skills:
            return ""
        lines = [
            "Available domain skills (call `load_skill` when a task matches a skill):"
        ]
        for s in self._skills.values():
            lines.append(f"- {s.name}: {s.description}")
        return "\n".join(lines)

    def load_skill(self, name: str) -> str:
        if name not in self._skills:
            available = ", ".join(self._skills.keys()) or "(none)"
            return f"Error: skill '{name}' not found. Available: {available}"
        text = self._skills[name].path.read_text(encoding="utf-8")
        _, body = _parse_frontmatter(text)
        return body

    def register_tool(self, registry: ToolRegistry) -> None:
        registry.register(
            ToolSpec(
                name="load_skill",
                description="Load the full domain instructions for a skill listed in the system prompt.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Exact skill name from the available skills list.",
                        }
                    },
                    "required": ["name"],
                },
                handler=lambda args: self.load_skill(args["name"]),
                requires_approval=False,
            )
        )