"""Safe deterministic AST + SymPy math solver and worked-step verifier.

Never uses Python eval() or exec() on untrusted text.
"""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional

import sympy as sp

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPONENT = 100
_MAX_EXPR_LEN = 200


@dataclass
class SolveResult:
    ok: bool
    answer: str = ""
    steps: list[str] | None = None
    expression: str = ""
    error: str = ""

    def format_worked(self) -> str:
        lines = list(self.steps or [])
        if self.ok and self.answer:
            lines.append(f"#### {self.answer}")
        return "\n".join(lines)


def format_number(value: sp.Expr | float | int | Decimal) -> str:
    """Format an exact or decimal numeric result cleanly without trailing noise."""
    if isinstance(value, Decimal):
        text = format(value.normalize(), "f")
        return text if text != "-0" else "0"
    if isinstance(value, sp.Integer):
        return str(int(value))
    if isinstance(value, sp.Rational):
        exact = float(value)
        if value.q == 1:
            return str(int(value.p))
        dec = Decimal(int(value.p)) / Decimal(int(value.q))
        if abs(dec - Decimal(str(round(exact, 6)))) < Decimal("1e-9"):
            return format(Decimal(str(round(exact, 6))).normalize(), "f")
        return str(value)
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(Decimal(str(round(value, 6))).normalize(), "f")
    simplified = sp.simplify(value)
    if simplified.is_number:
        num = sp.N(simplified)
        if num.is_real:
            try:
                f = float(num)
                if f.is_integer():
                    return str(int(f))
                return format(Decimal(str(round(f, 6))).normalize(), "f")
            except (OverflowError, ValueError, InvalidOperation):
                pass
    return str(simplified)


def safe_eval_arith(expr: str) -> sp.Expr:
    """Evaluate a pure arithmetic expression safely using Python's AST."""
    raw = expr.strip().replace(",", "").replace("×", "*").replace("÷", "/").replace("^", "**")
    raw = raw.replace("$", "")
    if not raw or len(raw) > _MAX_EXPR_LEN:
        raise ValueError("Empty or oversized expression")
    tree = ast.parse(raw, mode="eval")

    def _walk(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, int):
                return sp.Integer(node.value)
            return sp.Rational(str(node.value))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            val = _walk(node.operand)
            return -val if isinstance(node.op, ast.USub) else val
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Pow):
                if right.is_number and abs(float(right)) > _MAX_EXPONENT:
                    raise ValueError("Exponent exceeds safety limit")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("Division by zero")
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return sp.floor(left / right)
            if isinstance(node.op, ast.Mod):
                return left % right
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported syntax in expression: {type(node.op if hasattr(node, 'op') else node).__name__}")

    return sp.simplify(_walk(tree))


def verify_and_fix_annotations(text: str) -> tuple[str, int, int]:
    """Verify and deterministically fix GSM8K-style `<<expr=val>>` calculator tags.

    Returns (updated_text, verified_count, fixed_count).
    """
    verified = 0
    fixed = 0
    pattern = re.compile(r"<<([^<>=]+)=([^<>]*)>>")

    def _replace(match: re.Match[str]) -> str:
        nonlocal verified, fixed
        expr = match.group(1).strip()
        claimed = match.group(2).strip()
        try:
            computed = format_number(safe_eval_arith(expr))
        except Exception:
            return match.group(0)
        verified += 1
        if claimed.replace(",", "") != computed:
            fixed += 1
        return f"<<{expr}={computed}>>"

    return pattern.sub(_replace, text), verified, fixed


def parse_final_number(text: str) -> Optional[Decimal]:
    """Parse a GSM8K-style `#### <number>` final line strictly."""
    match = re.search(r"(?m)^####[ \t]*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\Z", text)
    if not match:
        return None
    try:
        return Decimal(match.group(1).replace(",", ""))
    except InvalidOperation:
        return None


def _try_solve_equation(text: str) -> Optional[SolveResult]:
    """Solve simple single-variable linear/polynomial equations like `solve 2*x + 3 = 11 for x`."""
    m = re.search(
        r"(?i)\bsolve\s+([0-9a-zA-Z\s\+\-\*/\^\(\)\.]+=[0-9a-zA-Z\s\+\-\*/\^\(\)\.]+?)(?:\s+for\s+([a-zA-Z])\b|\s*\?|\s*$)",
        text.strip(),
    )
    if not m:
        return None
    eq_str = m.group(1).strip().replace("^", "**")
    eq_str = re.sub(r"(\d)([a-zA-Z])", r"\1*\2", eq_str)
    if "=" not in eq_str:
        return None
    lhs_s, rhs_s = eq_str.split("=", 1)
    try:
        # Restrict symbols to single letters discovered in the equation
        var_names = sorted(set(re.findall(r"\b[a-zA-Z]\b", eq_str)))
        if not var_names:
            return None
        target_name = m.group(2) if m.group(2) else var_names[0]
        local_syms = {v: sp.Symbol(v) for v in var_names}
        lhs = sp.sympify(lhs_s, locals=local_syms, evaluate=True)
        rhs = sp.sympify(rhs_s, locals=local_syms, evaluate=True)
        eq = sp.Eq(lhs, rhs)
        sols = sp.solve(eq, local_syms[target_name])
        if not sols:
            return SolveResult(ok=False, expression=eq_str, error="No symbolic solution found")
        ans = ", ".join(format_number(s) for s in sols) if len(sols) > 1 else format_number(sols[0])
        steps = [
            f"Equation: {lhs_s.strip()} = {rhs_s.strip()}",
            f"Solve for {target_name}: {ans}",
        ]
        return SolveResult(ok=True, answer=ans, steps=steps, expression=eq_str)
    except Exception as exc:
        return SolveResult(ok=False, expression=eq_str, error=str(exc))


def _try_solve_percentage(text: str) -> Optional[SolveResult]:
    """Handle `<p>% of <n>` questions."""
    m = re.search(r"(?i)(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:,\d{3})*(?:\.\d+)?)", text)
    if not m:
        return None
    pct = Decimal(m.group(1))
    base = Decimal(m.group(2).replace(",", ""))
    val = (pct / Decimal("100")) * base
    ans = format_number(val)
    return SolveResult(
        ok=True,
        answer=ans,
        steps=[f"{pct}% of {base} = ({pct}/100) * {base} = <<({pct}/100)*{base}={ans}>>{ans}"],
        expression=f"({pct}/100)*{base}",
    )


def _try_solve_expression(text: str) -> Optional[SolveResult]:
    """Extract and safely evaluate standalone arithmetic expressions."""
    cleaned = text.strip()
    # Direct expression or prefixed with "calculate / compute / evaluate / what is"
    m = re.search(
        r"(?i)(?:what\s+is|calculate|compute|evaluate|find|=)\s*[:\s]*([\(\)\d\s\+\-\*/\^×÷\.,]+)\??\s*$",
        cleaned,
    )
    candidate = m.group(1).strip() if m else cleaned
    candidate = candidate.rstrip("?.! ").strip()
    if not re.fullmatch(r"[\d\s\+\-\*/\^×÷\(\)\.,]+", candidate):
        return None
    if not re.search(r"[\+\-\*/\^×÷]", candidate):
        return None
    try:
        val = safe_eval_arith(candidate)
        ans = format_number(val)
        return SolveResult(
            ok=True,
            answer=ans,
            steps=[f"{candidate} = <<{candidate}={ans}>>{ans}"],
            expression=candidate,
        )
    except Exception as exc:
        return SolveResult(ok=False, expression=candidate, error=str(exc))


def solve_math_prompt(text: str) -> SolveResult:
    """Attempt deterministic symbolic solving for math/arithmetic/equation prompts."""
    if not isinstance(text, str) or not text.strip():
        return SolveResult(ok=False, error="Empty prompt")
    for fn in (_try_solve_equation, _try_solve_percentage, _try_solve_expression):
        res = fn(text)
        if res is not None:
            return res
    return SolveResult(ok=False, error="No deterministic math pattern matched")
