from pathlib import Path
from typing import Any
import subprocess
from harness.tools import ToolRegistry, ToolSpec, _safe_resolve


def _run_dotnet(args: list[str], cwd: Path, timeout: int = 120) -> str:
    try:
        proc = subprocess.run(
            ["dotnet", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = proc.stdout.strip() or "(empty)"
        err = proc.stderr.strip() or "(empty)"
        return f"EXIT_CODE: {proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    except subprocess.TimeoutExpired:
        return f"EXIT_CODE: -1\nERROR: dotnet command timed out after {timeout}s."
    except FileNotFoundError:
        return "EXIT_CODE: -1\nERROR: dotnet CLI not found in PATH."


def register_dotnet_verifiers(registry: ToolRegistry, workspace_root: Path) -> None:
    def dotnet_build(args: dict[str, Any]) -> str:
        rel = args.get("project_path", ".")
        target = _safe_resolve(workspace_root, rel)
        return _run_dotnet(["build", "--nologo"], cwd=target)

    def dotnet_test(args: dict[str, Any]) -> str:
        rel = args.get("project_path", ".")
        target = _safe_resolve(workspace_root, rel)
        return _run_dotnet(["test", "--nologo", "--verbosity", "minimal"], cwd=target)

    registry.register(
        ToolSpec(
            name="dotnet_build",
            description="Run `dotnet build --nologo` in a project/solution directory and return exit code and compiler diagnostics.",
            parameters={
                "type": "object",
                "properties": {
                    "project_path": {
                        "type": "string",
                        "description": "Relative path to the .NET project or solution directory, default '.'",
                    }
                },
            },
            handler=dotnet_build,
            requires_approval=False,
        )
    )
    registry.register(
        ToolSpec(
            name="dotnet_test",
            description="Run `dotnet test --nologo` in a project/solution directory and return test results.",
            parameters={
                "type": "object",
                "properties": {
                    "project_path": {
                        "type": "string",
                        "description": "Relative path to the .NET test project or solution directory, default '.'",
                    }
                },
            },
            handler=dotnet_test,
            requires_approval=False,
        )
    )