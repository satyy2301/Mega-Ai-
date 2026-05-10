"""
Code Execution Sandbox — runs Python snippets via subprocess.
Returns stdout, stderr, and exit code.
Failure modes: timeout, empty code, import restriction violations.
"""
from __future__ import annotations

import asyncio
import sys
import textwrap

from app.config import settings
from app.tools.base import BaseTool, ToolResult

# Blocked imports for safety
_BLOCKED_IMPORTS = {
    "os", "subprocess", "sys", "shutil", "socket", "requests",
    "urllib", "httpx", "aiohttp", "ftplib", "smtplib", "paramiko",
    "importlib", "ctypes", "cffi",
}

_SAFE_PREAMBLE = textwrap.dedent("""\
    import math, random, json, re, datetime, collections, itertools, functools
    from typing import Any, List, Dict, Optional
""")


class CodeExecutorTool(BaseTool):
    name = "code_executor"
    description = "Execute a Python code snippet in a sandboxed environment. Returns stdout, stderr, and exit code."
    timeout_seconds = settings.CODE_EXEC_TIMEOUT_SECONDS

    async def _execute(self, code: str = "") -> ToolResult:
        if not code or not code.strip():
            return ToolResult(
                success=False,
                data=self.MALFORMED_RESULT,
                error="No code provided",
                failure_mode="malformed",
            )

        # Basic static check for blocked imports
        for blocked in _BLOCKED_IMPORTS:
            if f"import {blocked}" in code or f"from {blocked}" in code:
                return ToolResult(
                    success=False,
                    data={
                        "stdout": "",
                        "stderr": f"SecurityError: Import of '{blocked}' is not allowed in the sandbox.",
                        "exit_code": 1,
                        "blocked_import": blocked,
                    },
                    error=f"Blocked import: {blocked}",
                    failure_mode="malformed",
                )

        full_code = _SAFE_PREAMBLE + "\n" + code

        try:
            proc = await asyncio.wait_for(
                asyncio.create_subprocess_exec(
                    sys.executable, "-c", full_code,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                ),
                timeout=self.timeout_seconds,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.timeout_seconds,
            )
            stdout = stdout_bytes.decode("utf-8", errors="replace")[:4096]
            stderr = stderr_bytes.decode("utf-8", errors="replace")[:2048]
            exit_code = proc.returncode

            if exit_code != 0 and not stderr:
                stderr = "Non-zero exit code with no stderr output."

            return ToolResult(
                success=exit_code == 0,
                data={"stdout": stdout, "stderr": stderr, "exit_code": exit_code},
            )

        except asyncio.TimeoutError:
            return ToolResult(
                success=False,
                data={**self.TIMEOUT_RESULT, "stdout": "", "stderr": "Execution timed out", "exit_code": -1},
                error="Execution timed out",
                failure_mode="timeout",
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                data={"stdout": "", "stderr": str(exc), "exit_code": -1},
                error=str(exc),
                failure_mode="unknown",
            )
