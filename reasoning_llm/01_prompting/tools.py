"""
External "tools" the model can use:
  - calculate(): a safe arithmetic evaluator (used by ReAct)
  - run_python(): runs model-written Python in a separate process with a timeout (used by PAL)
"""

import ast
import operator
import re
import subprocess
import sys
import tempfile

# Only these arithmetic operators are allowed in calculate().
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node):
    """Recursively evaluate a parsed expression, allowing only numbers and arithmetic operators."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:  # avoid gigantic numbers
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculate(expression: str) -> str:
    """
    Evaluate an arithmetic expression like '(23 - 5) * 3' WITHOUT using eval() (which could run any code).
    ast.parse turns the text into a syntax tree; _eval_node only accepts numeric nodes and + - * / etc.
    Returns the result as text, or an error message the model can read and react to.
    """
    cleaned = expression.replace(",", "").replace("$", "").replace("x", "*").replace("×", "*").strip()
    try:
        value = _eval_node(ast.parse(cleaned, mode="eval").body)
    except Exception as e:  # anything the model writes may be malformed; report it back as text
        return f"Error: could not calculate '{expression}' ({e})"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(round(value, 6) if isinstance(value, float) else value)


def extract_code(text: str) -> str:
    """Return the code inside the first ```python ... ``` block, or the whole text if there is none."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return match.group(1) if match else text


def run_python(code: str, timeout: float = 5.0) -> str | None:
    """
    Run model-written code and return the last line it prints (as text).
    Normally the code defines solution() and we print its result; if the model instead wrote a plain
    script that prints the answer itself, we just use that script's output.

    Safety: the code runs in a SEPARATE Python process (so a crash cannot affect us), in isolated
    mode (-I: ignores env vars and the user's site-packages), inside an empty temporary folder,
    and it is killed after `timeout` seconds (so an infinite loop cannot hang the run).
    This is a basic guard for buggy code, not a full security sandbox.
    """
    # globals() = the names defined at the top level of the program; call solution() only if it exists.
    program = code + "\n\nif 'solution' in globals():\n    print(solution())\n"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", program],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return None
    if result.returncode != 0:
        return None
    lines = result.stdout.strip().splitlines()
    return lines[-1] if lines else None
