"""Safe AST-based numeric expression evaluator (no Python eval()).

Allows only numeric literals, whitelisted variable names, whitelisted function
calls, and standard arithmetic operators (+, -, *, /, **). Rejects attribute
access, subscripts, lambdas, comprehensions, and arbitrary calls.
"""
from __future__ import annotations

import ast
import operator
from typing import Any, Callable

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_numeric(expr: str, env: dict[str, Any]) -> float:
    """Safely evaluate a numeric formula expression using an AST whitelist."""
    text = expr.strip()
    if not text:
        raise ValueError("empty_expression")
    tree = ast.parse(text, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ValueError(f"disallowed_constant:{type(node.value).__name__}")
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"unknown_name:{node.id}")
            val = env[node.id]
            if callable(val):
                raise ValueError(f"function_used_as_value:{node.id}")
            return float(val)
        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"disallowed_unary_op:{type(node.op).__name__}")
            return op_fn(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"disallowed_bin_op:{type(node.op).__name__}")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError(f"exponent_out_of_bounds:{right}")
            return op_fn(left, right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in env:
                raise ValueError("disallowed_call")
            fn = env[node.func.id]
            if not callable(fn):
                raise ValueError(f"not_callable:{node.func.id}")
            if node.keywords:
                raise ValueError("keyword_args_disallowed")
            args = [_eval(a) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"disallowed_ast_node:{type(node).__name__}")

    result = _eval(tree)
    return float(result)
