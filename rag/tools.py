"""Bounded source access. No shell, model-generated regex, or writes to source files."""

import ast
import hashlib
import operator
from pathlib import Path

from .schemas import Passage


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SourceFiles:
    def __init__(self, root: Path, max_bytes: int = 2_000_000):
        self.root = root.resolve()
        self.max_bytes = max_bytes

    def safe(self, path: str) -> Path:
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root) or target.suffix.lower() != ".md":
            raise ValueError("Only Markdown files inside the source root are allowed")
        if not target.is_file():
            raise ValueError(f"Source file not found: {path}")
        if target.stat().st_size > self.max_bytes:
            raise ValueError(f"Source exceeds {self.max_bytes} byte limit: {path}")
        return target

    def text(self, path: str) -> str:
        # Read bytes directly: offsets and hashes must use the same newline representation.
        raw = self.safe(path).read_bytes()
        if len(raw) > self.max_bytes:
            raise ValueError("Source grew past the file size limit")
        return raw.decode("utf-8")

    def list_files(self, limit: int = 10000) -> list[str]:
        if not self.root.is_dir():
            raise ValueError(f"Source directory does not exist: {self.root}")
        paths = []
        for p in sorted(self.root.rglob("*.md")):
            if any(part.startswith(".") for part in p.relative_to(self.root).parts):
                continue
            # Reject escaped symlinks rather than indexing content outside the boundary.
            self.safe(str(p.relative_to(self.root)))
            paths.append(str(p.relative_to(self.root)).replace("\\", "/"))
            if len(paths) > limit:
                raise ValueError("Too many source documents")
        return paths

    def read_file(self, path: str, start_line: int = 1, limit: int = 50) -> Passage:
        if not 1 <= limit <= 150 or start_line < 1:
            raise ValueError("Read requires start_line >= 1 and 1 <= limit <= 150")
        full = self.text(path)
        lines = full.splitlines(keepends=True)
        if start_line > len(lines):
            raise ValueError("Read starts past the end of the document")
        start = sum(map(len, lines[: start_line - 1]))
        excerpt = "".join(lines[start_line - 1 : start_line - 1 + limit])
        if len(excerpt) > 12000:
            excerpt = excerpt[:12000]
        end_line = start_line + excerpt.rstrip("\r\n").count("\n")
        doc_hash = digest(full)
        return Passage(
            id=digest(f"{path}:{doc_hash}:{start}:{start + len(excerpt)}"),
            file=path,
            start_line=start_line,
            end_line=end_line,
            char_start=start,
            char_end=start + len(excerpt),
            document_hash=doc_hash,
            text=excerpt,
        )

    def grep(self, pattern: str, limit: int = 8) -> list[Passage]:
        if not pattern or len(pattern) > 200 or not 1 <= limit <= 30:
            raise ValueError("Use a nonempty literal pattern <= 200 chars and limit <= 30")
        result = []
        needle = pattern.casefold()
        for path in self.list_files():
            for i, line in enumerate(self.text(path).splitlines(), 1):
                if needle in line.casefold():
                    result.append(self.read_file(path, max(1, i - 2), 6))
                    if len(result) >= limit:
                        return result
        return result


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(expression: str) -> float:
    """Evaluate bounded numeric arithmetic only; never eval() model text."""
    if len(expression) > 200:
        raise ValueError("Expression is too long")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 40:
        raise ValueError("Expression is too complex")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            value = _OPS[type(node.op)](visit(node.left), visit(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        else:
            raise ValueError("Only numbers and +, -, *, / are supported")
        if not -1e15 <= value <= 1e15:
            raise ValueError("Arithmetic exceeds numeric limits")
        return value

    return visit(tree.body)
