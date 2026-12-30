"""Read Python code from .py files and Jupyter notebooks."""

import ast
import json
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".ipynb_checkpoints", "site-packages"}


def iter_code_files(root):
    """Yield every .py and .ipynb file under root (or root itself if it is a file)."""
    root = Path(root)
    if root.is_file():
        if root.suffix in {".py", ".ipynb"}:
            yield root
        return
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix in {".py", ".ipynb"}:
            yield path


def read_code(path):
    """Return the Python source of a file as one string.

    For notebooks, code cells are joined in order. Shell lines (!pip ...) and
    magics (%matplotlib ...) are replaced with blank lines so line numbers
    still match the joined source and the code still parses.
    """
    path = Path(path)
    if path.suffix != ".ipynb":
        return path.read_text(encoding="utf-8", errors="replace")

    notebook = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    lines = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        cell_lines = ["" if _is_shell_line(line) else line for line in source.splitlines()]
        try:
            ast.parse("\n".join(cell_lines))
        except SyntaxError:
            # A cell that still is not valid Python (other notebook-only syntax) is
            # blanked out, so one odd cell does not stop the rest being checked.
            cell_lines = [""] * len(cell_lines)
        lines.extend(cell_lines)
        lines.append("")
    return "\n".join(lines)


def _is_shell_line(line):
    """True for notebook-only lines such as !pip install, %matplotlib inline or a bare pip install."""
    stripped = line.lstrip()
    return stripped.startswith(("!", "%")) or stripped.split(" ", 1)[0] in {"pip", "conda", "apt-get"}


def read_text_for_scan(path):
    """Return all human-readable text of a file: code, markdown and notebook outputs."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix != ".ipynb":
        return raw
    try:
        notebook = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    parts = []
    for cell in notebook.get("cells", []):
        source = cell.get("source", "")
        parts.append("".join(source) if isinstance(source, list) else source)
        for output in cell.get("outputs", []):
            text = output.get("text") or output.get("data", {}).get("text/plain", "")
            parts.append("".join(text) if isinstance(text, list) else str(text))
    return "\n".join(parts)
