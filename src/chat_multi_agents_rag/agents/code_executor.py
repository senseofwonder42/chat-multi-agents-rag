"""Sandboxed Python code executor node.

Reads ``pending_code`` from the graph state and executes each code block
in a restricted Python namespace.  Dangerous operations (``os``,
``sys``, ``open``, ``exec`` inside user code, etc.) are rejected before
execution.

The security model is *defence-in-depth*: static analysis rejects
obviously dangerous patterns, and the execution namespace is limited to
a whitelist of safe modules.

.. warning::

   This is **not** a fully secure sandbox.  It is suitable for a demo /
   internal-tool context.  For production use, consider running code in
   a separate subprocess or container.
"""

import contextlib
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from io import StringIO
from typing import Any

from langchain_core.messages import AIMessage

from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.core.constants import (
    AGENT_CODE_EXECUTOR,
    CODE_EXEC_TIMEOUT,
)
from chat_multi_agents_rag.core.logging import logger

# ── Safety configuration ─────────────────────────────────────────────

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "statistics",
        "datetime",
        "json",
        "random",
        "re",
        "itertools",
        "collections",
        "typing",
        "functools",
        "operator",
        "string",
        "textwrap",
        "decimal",
        "fractions",
    }
)

DANGEROUS_PATTERNS: tuple[str, ...] = (
    "import os",
    "import sys",
    "import subprocess",
    "import shutil",
    "__import__",
    "open(",
    "exec(",
    "eval(",
    "__builtins__",
    "__class__",
    "__subclasses__",
    "globals(",
    "locals(",
    "compile(",
    "getattr(",
    "setattr(",
    "delattr(",
)


def _validate_code(code: str) -> str | None:
    """Check code for dangerous patterns.

    Args:
        code: Python source code to validate.

    Returns:
        An error message string if the code is rejected,
        or ``None`` if the code is safe to execute.
    """
    lower = code.lower()
    for pattern in DANGEROUS_PATTERNS:
        if pattern.lower() in lower:
            return (
                f"❌ Code rejeté : utilisation interdite de "
                f"``{pattern.rstrip('(')}``."
            )

    # Validate imports against whitelist
    for line in code.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            parts = re.split(r"\s+", stripped)
            if len(parts) > 1:
                module_name = parts[1].split(".")[0]
                if module_name not in ALLOWED_IMPORTS:
                    return (
                        f"❌ Import non autorisé : ``{module_name}``. "
                        f"Modules autorisés : "
                        f"{', '.join(sorted(ALLOWED_IMPORTS))}"
                    )
    return None


def _build_safe_globals() -> dict[str, Any]:
    """Build a restricted globals dict for exec().

    Returns:
        A globals dict with only safe builtins and whitelisted modules.
    """
    import collections
    import datetime as dt
    import functools
    import itertools
    import json
    import math
    import operator
    import random
    import re as regex_module
    import statistics
    import string
    import textwrap

    # Provide a restricted builtins set
    safe_builtins = {
        "print": print,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "sorted": sorted,
        "reversed": reversed,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "any": any,
        "all": all,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "type": type,
        "hasattr": hasattr,
        "id": id,
        "repr": repr,
        "chr": chr,
        "ord": ord,
        "hex": hex,
        "oct": oct,
        "bin": bin,
        "pow": pow,
        "divmod": divmod,
        "format": format,
        "input": lambda *_: "",  # no-op
        "True": True,
        "False": False,
        "None": None,
    }

    return {
        "__builtins__": safe_builtins,
        "math": math,
        "statistics": statistics,
        "datetime": dt,
        "json": json,
        "random": random,
        "re": regex_module,
        "itertools": itertools,
        "collections": collections,
        "functools": functools,
        "operator": operator,
        "string": string,
        "textwrap": textwrap,
    }


def _run_in_sandbox(
    code: str,
    safe_globals: dict[str, Any],
) -> str:
    """Run code in a sandboxed namespace (target for thread).

    Args:
        code: Python source code to run.
        safe_globals: Restricted globals dict.

    Returns:
        Execution output string.
    """
    stdout_buf = StringIO()
    local_vars: dict[str, Any] = {}

    with contextlib.redirect_stdout(stdout_buf):
        exec(code, safe_globals, local_vars)  # noqa: S102

    stdout_val = stdout_buf.getvalue()

    # Try to evaluate the last expression for its value
    code_lines = code.strip().splitlines()
    last_line = (
        code_lines[-1].strip() if code_lines else ""
    )
    result_output = ""

    skip_prefixes = (
        "import", "from", "def", "class", "if",
        "for", "while", "try", "#", "return",
        "elif", "else", "except", "finally",
        "with", "raise", "pass", "break",
        "continue", "assert",
    )
    if last_line and not last_line.startswith(skip_prefixes):
        try:
            result = eval(  # noqa: S307
                last_line, safe_globals, local_vars,
            )
            if result is not None:
                result_output = (
                    f"\n📊 Résultat: {result}"
                )
        except Exception:
            pass

    output = stdout_val + result_output
    return (
        output.strip()
        if output.strip()
        else "✅ Exécution terminée (aucune sortie)."
    )


def _execute_code_block(
    code: str,
    timeout: int = CODE_EXEC_TIMEOUT,
) -> str:
    """Execute a single code block in a sandboxed namespace.

    Uses ``ThreadPoolExecutor`` for timeout enforcement, which
    works correctly from any thread (unlike ``signal.SIGALRM``).

    Args:
        code: Python source code to run.
        timeout: Maximum execution time in seconds.

    Returns:
        Execution output (stdout + last expression result), or an
        error message.
    """
    # Static validation
    error = _validate_code(code)
    if error:
        return error

    safe_globals = _build_safe_globals()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                _run_in_sandbox, code, safe_globals,
            )
            return future.result(timeout=timeout)

    except TimeoutError:
        return (
            f"⏰ Exécution interrompue : "
            f"délai de {timeout}s dépassé."
        )
    except Exception as exc:
        return f"❌ Erreur : {type(exc).__name__}: {exc}"


# ── LangGraph node ───────────────────────────────────────────────────


def create_code_executor_node() -> Any:
    """Build the code executor graph node.

    Reads ``pending_code`` from state and executes each block.
    If no code is pending, passes through without action.

    Returns:
        A callable ``(state) -> partial_state`` for LangGraph.
    """

    def code_executor_node(
        state: GlobalState,
    ) -> dict[str, Any]:
        """Execute pending code blocks and return results."""
        pending: list[dict[str, str]] = state.get(
            "pending_code", [],
        )

        if not pending:
            logger.info(
                "[code_executor] No pending code — pass-through",
            )
            return {"pending_code": []}

        logger.info(
            "[code_executor] Executing {} code block(s)",
            len(pending),
        )

        results: list[str] = []
        for i, block in enumerate(pending):
            language = block.get("language", "python")
            code = block.get("code", "")

            if language.lower() != "python":
                results.append(
                    f"⚠️ Bloc {i + 1}: seul Python est supporté "
                    f"(reçu: {language})"
                )
                continue

            logger.info(
                "[code_executor] Running block {} ({} chars)",
                i + 1,
                len(code),
            )
            output = _execute_code_block(code)
            results.append(
                f"**Bloc {i + 1}:**\n```\n{output}\n```",
            )

        # Build result message
        execution_summary = (
            "⚡ **Résultat de l'exécution du code :**\n\n"
            + "\n\n".join(results)
        )

        response = AIMessage(content=execution_summary)

        # Update agent context
        agent_contexts = dict(
            state.get("agent_contexts", {}),
        )
        agent_contexts.setdefault(AGENT_CODE_EXECUTOR, [])
        agent_contexts[AGENT_CODE_EXECUTOR].append(response)

        agents_used = list(state.get("agents_used", []))
        agents_used.append(AGENT_CODE_EXECUTOR)

        logger.info(
            "[code_executor] Execution complete ({} blocks)",
            len(results),
        )

        return {
            "messages": [response],
            "agent_contexts": agent_contexts,
            "agents_used": agents_used,
            "pending_code": [],  # Clear pending code
        }

    return code_executor_node
