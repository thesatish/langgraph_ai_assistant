"""Safe Restricted Python Execution Environment for Mathematical and Data Operations."""

import ast
import contextlib
import datetime
import io
import json
import math
import multiprocessing
import random
import statistics
import sys
from typing import Any, Dict, List, Optional, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.logging import logger

_DISALLOWED_NAMES = {
    "__import__",
    "eval",
    "exec",
    "open",
    "compile",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "input",
    "breakpoint",
    "memoryview",
}

_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def _validate_ast_safety(tree: ast.AST) -> None:
    """Ensure AST does not contain imports, dunders, or unauthorized function calls."""
    for node in ast.walk(tree):
        # Disallow imports
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise PermissionError("Security Violation: Module imports ('import', 'from ... import') are forbidden.")

        # Disallow accessing private dunder attributes
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise PermissionError(f"Security Violation: Access to dunder attribute '{node.attr}' is forbidden.")

        # Disallow dangerous names in function calls
        if isinstance(node, ast.Name):
            if node.id in _DISALLOWED_NAMES or node.id.startswith("__"):
                raise PermissionError(f"Security Violation: Access to restricted identifier '{node.id}' is forbidden.")


def _sandbox_worker(code_str: str, queue: Any) -> None:
    """Isolated subprocess worker executing code in restricted sandbox."""
    try:
        tree = ast.parse(code_str)
        _validate_ast_safety(tree)

        sandbox_globals: Dict[str, Any] = {
            "__builtins__": _SAFE_BUILTINS,
            "math": math,
            "statistics": statistics,
            "datetime": datetime,
            "json": json,
            "random": random,
        }

        stdout_capture = io.StringIO()
        with contextlib.redirect_stdout(stdout_capture):
            compiled = compile(tree, "<restricted_sandbox>", "exec")
            exec(compiled, sandbox_globals)

        queue.put(("success", stdout_capture.getvalue().strip()))
    except Exception as exc:
        queue.put(("error", str(exc)))


def execute_restricted_python(code: str, timeout_seconds: float = 3.0) -> str:
    """Execute Python code in an isolated subprocess with AST validation and strict timeout."""
    code = code.strip()
    if not code:
        return "Error: Empty Python code provided."

    # Pre-validate AST in parent process for fast syntax/security error feedback
    try:
        tree = ast.parse(code)
        _validate_ast_safety(tree)
    except SyntaxError as e:
        return f"Syntax Error: {e}"
    except PermissionError as e:
        return str(e)
    except Exception as e:
        return f"Validation Error: {e}"

    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=_sandbox_worker, args=(code, queue))
    process.start()
    process.join(timeout=timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        return f"Execution Timeout Error: Code execution exceeded {timeout_seconds}s limit."

    if not queue.empty():
        status, result = queue.get()
        if status == "error":
            return f"Runtime Error: {result}"
        return result if result else "Code executed successfully with no stdout output."

    return "Code executed with no output returned."


class PythonExecutionInput(BaseModel):
    """Input parameters for Python Execution Tool."""
    code: str = Field(
        description="Python code to execute for data analysis, array manipulation, statistics, or complex calculations. Code must be safe and restricted (no imports, no file/OS access)."
    )


class PythonExecutionTool(BaseTool):
    """Tool that safely executes sandboxed Python code for statistical, array, and data transformations."""
    name: str = "python_interpreter"
    description: str = (
        "Useful for running Python code to perform data transformations, statistics (mean, median, stdev), "
        "complex algorithms, and matrix/array simulations. "
        "The environment is strictly sandboxed with built-in math, statistics, and datetime modules."
    )
    args_schema: Type[BaseModel] = PythonExecutionInput

    def _run(self, code: str) -> str:
        return execute_restricted_python(code)

    async def _arun(self, code: str) -> str:
        return self._run(code)


python_execution_tool = PythonExecutionTool()
