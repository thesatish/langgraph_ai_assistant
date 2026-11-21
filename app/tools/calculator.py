"""Safe Mathematical Calculator Tool for LangGraph Agent."""

import ast
import math
import operator
import re
from typing import Any, Dict, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.logging import logger

_OPERATORS: Dict[Type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "ceil": math.ceil,
    "floor": math.floor,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
}


def _preprocess_percentage(expr: str) -> str:
    """Preprocess common percentage syntax like '25% of 5000' -> '(25 / 100) * 5000'."""
    cleaned = expr.strip()
    # Match patterns like "X% of Y" or "X percent of Y"
    percent_of_pattern = re.compile(
        r"([\d\.]+)\s*(?:%|percent)\s*(?:of|\*)\s*([\d\.]+)", re.IGNORECASE
    )
    cleaned = percent_of_pattern.sub(r"((\1 / 100.0) * \2)", cleaned)

    # Match standalone percentage like "25%" -> "(25 / 100.0)"
    standalone_percent_pattern = re.compile(r"([\d\.]+)\s*%", re.IGNORECASE)
    cleaned = standalone_percent_pattern.sub(r"(\1 / 100.0)", cleaned)
    return cleaned


def _eval_ast(node: ast.AST) -> float:
    """Recursively and safely evaluate an AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    elif isinstance(node, ast.BinOp):
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        op_type = type(node.op)
        if op_type in _OPERATORS:
            if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                raise ZeroDivisionError("Division by zero is undefined.")
            return _OPERATORS[op_type](left, right)
        raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
    elif isinstance(node, ast.UnaryOp):
        operand = _eval_ast(node.operand)
        op_type = type(node.op)
        if op_type in _OPERATORS:
            return _OPERATORS[op_type](operand)
        raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCTIONS:
            func = _SAFE_FUNCTIONS[node.func.id]
            args = [_eval_ast(arg) for arg in node.args]
            return func(*args)
        raise ValueError(f"Unsupported function call: {ast.dump(node.func)}")
    elif isinstance(node, ast.Name):
        if node.id in _SAFE_FUNCTIONS and isinstance(_SAFE_FUNCTIONS[node.id], (int, float)):
            return float(_SAFE_FUNCTIONS[node.id])
        raise ValueError(f"Variable '{node.id}' is not defined.")
    else:
        raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def safe_calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely using AST parsing."""
    try:
        preprocessed = _preprocess_percentage(expression)
        parsed = ast.parse(preprocessed, mode="eval")
        result = _eval_ast(parsed)
        # Format clean integer if whole number
        if math.isclose(result, round(result), abs_tol=1e-9):
            return str(int(round(result)))
        return f"{result:.6g}"
    except ZeroDivisionError as e:
        return f"Math Error: {e}"
    except (SyntaxError, ValueError) as e:
        return f"Calculation Error: {e}"
    except Exception as e:
        logger.error(f"Unexpected error in calculator: {e}", exc_info=True)
        return f"Calculation Error: {e}"


class CalculatorInput(BaseModel):
    """Input schema for the calculator tool."""
    expression: str = Field(
        description="Mathematical expression to evaluate, e.g., '25 * 5000 / 100', '25% of 5000', 'sqrt(144) + 12', '(5000 - 1200) * 0.15'."
    )


class CalculatorTool(BaseTool):
    """Tool for performing mathematical calculations safely."""
    name: str = "calculator"
    description: str = (
        "Useful for performing mathematical calculations, arithmetic (+, -, *, /), "
        "percentage calculations (e.g. '25% of 5000'), powers, and basic math functions (sqrt, round, abs)."
    )
    args_schema: Type[BaseModel] = CalculatorInput

    def _run(self, expression: str) -> str:
        return safe_calculate(expression)

    async def _arun(self, expression: str) -> str:
        return self._run(expression)


calculator_tool = CalculatorTool()

