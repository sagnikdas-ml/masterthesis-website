import ast
import io
import json
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def problems(source, name):
    found = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and not (token.start[0] == 1 and token.string.startswith("#!")):
            found.append(f"{name}:{token.start[0]}: comment")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                found.append(f"{name}:{first.lineno}: docstring")
    return found


def main():
    found, checked = [], 0
    for path in sorted(ROOT.rglob("*.py")):
        if any(part in {".git", "node_modules", ".venv", "venv"} for part in path.parts):
            continue
        checked += 1
        found += problems(path.read_text(encoding="utf-8"), str(path.relative_to(ROOT)))
    for path in sorted(ROOT.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                checked += 1
                source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
                found += problems(source, f"{path.relative_to(ROOT)}[cell {index}]")
    for line in found:
        print(line)
    print(f"{checked} Python sources checked, {len(found)} comments or docstrings found")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
