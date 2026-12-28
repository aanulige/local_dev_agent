import argparse
from pathlib import Path
from harness.llm import LocalLLM, LLMConfig
from harness.tools import ToolRegistry, register_builtin_fs_tools
from harness.skills import SkillManager
from harness.loop import AgentLoop
from harness.compaction import CompactionConfig
from harness.mcp_bridge import MCPBridge
from verifiers.dotnet_verifier import register_dotnet_verifiers


BASE_SYSTEM_PROMPT = """You are a precise local software engineering agent.
Follow these rules strictly:
1. Never guess file contents or build results—use tools to inspect and verify.
2. When a task matches an available skill, call `load_skill` first before making changes.
3. Keep answers concise, accurate, and grounded in actual tool outputs.
"""


def build_agent(
    workspace: Path,
    max_steps: int,
    compact_tokens: int = 12000,
    mcp_bridge: MCPBridge | None = None,
    mcp_config: Path | None = None,
) -> tuple[AgentLoop, SkillManager, ToolRegistry, list[str]]:
    registry = ToolRegistry()
    register_builtin_fs_tools(registry, workspace)
    register_dotnet_verifiers(registry, workspace)

    skills_dir = Path(__file__).resolve().parent / "skills"
    skill_manager = SkillManager(skills_dir)
    skill_manager.register_tool(registry)

    mcp_servers: list[str] = []
    if mcp_bridge is not None and mcp_config is not None:
        mcp_servers = mcp_bridge.connect_from_config(mcp_config)
        mcp_bridge.register_tools(registry)

    catalog = skill_manager.catalog_prompt()
    system_prompt = BASE_SYSTEM_PROMPT + ("\n" + catalog if catalog else "")

    llm = LocalLLM(LLMConfig())
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        system_prompt=system_prompt,
        max_steps=max_steps,
        compaction=CompactionConfig(trigger_tokens=compact_tokens),
    )
    return agent, skill_manager, registry, mcp_servers


def main() -> None:
    default_mcp_config = Path(__file__).resolve().parent / "mcp_servers.json"

    parser = argparse.ArgumentParser(description="Local MLX Dev Agent")
    parser.add_argument("--workspace", default=".", help="Target workspace directory")
    parser.add_argument("--max-steps", type=int, default=10, help="Max tool loop steps per turn")
    parser.add_argument(
        "--compact-tokens",
        type=int,
        default=12000,
        help="Auto-compact older history when prompt_tokens reaches this threshold",
    )
    parser.add_argument(
        "--mcp-config",
        default=str(default_mcp_config),
        help="Path to mcp_servers.json (pass empty string to disable MCP)",
    )
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    mcp_config = Path(args.mcp_config).resolve() if args.mcp_config else None

    with MCPBridge() as mcp_bridge:
        agent, skill_manager, registry, mcp_servers = build_agent(
            workspace=workspace,
            max_steps=args.max_steps,
            compact_tokens=args.compact_tokens,
            mcp_bridge=mcp_bridge,
            mcp_config=mcp_config,
        )

        print(f"Workspace : {workspace}")
        print(f"MCP       : {mcp_servers or '(none)'}")
        print(f"Tools     : {[s['function']['name'] for s in registry.openai_schemas()]}")
        print(f"Skills    : {skill_manager.catalog_prompt() or '(none)'}")
        print(f"Compact   : auto at {args.compact_tokens} prompt tokens")
        print("Commands  : /status, /compact, exit\n")

        while True:
            try:
                user_input = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_input or user_input.lower() in ("exit", "quit"):
                print("Bye!")
                break
            if user_input == "/status":
                print(f"[Status] {agent.status_summary()}\n")
                continue
            if user_input == "/compact":
                did_compact, _ = agent.compact(force=True)
                if not did_compact:
                    print("[Compaction] Not enough older turns to compact yet.\n")
                continue

            answer = agent.run(user_input)
            print(f"\nAgent>\n{answer}\n")


if __name__ == "__main__":
    main()