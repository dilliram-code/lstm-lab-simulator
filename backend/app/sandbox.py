"""Isolated, AST-validated Python code sandbox for the Interactive Python Coding Lab."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile

ALLOWED_MODULES = {
    "math",
    "statistics",
    "random",
    "numpy",
    "pandas",
    "sklearn",
    "torch",
    "json",
}

FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
}

FORBIDDEN_ATTRS = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__closure__",
    "__class__",
    "__mro__",
    "__bases__",
    "__dict__",
    "system",
    "popen",
    "spawn",
}


class SandboxSecurityError(ValueError):
    pass


def validate_code_ast(source: str) -> None:
    if len(source) > 15000:
        raise SandboxSecurityError("Code length exceeds 15,000 character limit.")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise SandboxSecurityError(f"SyntaxError on line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_MODULES:
                    raise SandboxSecurityError(
                        f"Import '{alias.name}' is not permitted in the sandbox. Allowed: {sorted(ALLOWED_MODULES)}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_MODULES:
                raise SandboxSecurityError(
                    f"Import from '{node.module}' is not permitted in the sandbox. Allowed: {sorted(ALLOWED_MODULES)}"
                )
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                raise SandboxSecurityError(f"Builtin '{node.id}' is disabled in the sandbox.")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS or node.attr.startswith("__"):
                raise SandboxSecurityError(f"Dunder/restricted attribute '{node.attr}' is blocked.")


def execute_python_sandboxed(source: str, timeout_seconds: int = 8) -> dict:
    validate_code_ast(source)

    runner_wrapper = f"""
import sys
import math
import json
import random
import statistics

# Execute user code in clean namespace
_user_code = {source!r}
exec(compile(_user_code, "<coding-lab>", "exec"), {{"__name__": "__main__"}})
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = os.path.join(tmpdir, "run.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(runner_wrapper)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }

        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            return {
                "success": proc.returncode == 0,
                "stdout": proc.stdout[:12000],
                "stderr": proc.stderr[:4000],
                "exitCode": proc.returncode,
                "sandboxed": True,
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout_seconds} seconds.",
                "exitCode": -1,
                "sandboxed": True,
            }
