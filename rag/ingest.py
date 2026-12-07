"""Heading-aware, token-bounded chunks preserving exact character and line offsets."""

import bisect
import re

from .schemas import Passage
from .tools import SourceFiles, digest


def chunk_document(
    path: str, text: str, tokenizer, size: int = 180, overlap: int = 30
) -> list[Passage]:
    if not text.strip():
        return []
    if size <= overlap or overlap < 0:
        raise ValueError("Chunk size must exceed nonnegative overlap")
    line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
    headings = list(re.finditer(r"(?m)^#{1,6}\s+(.+)$", text))
    boundaries = sorted({0, len(text), *(m.start() for m in headings)})
    document_hash = digest(text)
    passages = []
    for section_start, section_end in zip(boundaries, boundaries[1:], strict=False):
        section = text[section_start:section_end]
        section_headings = [m.group(1).strip() for m in headings if m.start() <= section_start]
        heading = section_headings[-1] if section_headings else ""
        encoded = tokenizer(
            section, add_special_tokens=False, return_offsets_mapping=True, truncation=False
        )
        offsets = [(a, b) for a, b in encoded["offset_mapping"] if b > a]
        at = 0
        while at < len(offsets):
            stop = min(at + size, len(offsets))
            a = section_start + offsets[at][0]
            b = section_start + offsets[stop - 1][1]
            content = text[a:b]
            passages.append(
                Passage(
                    id=digest(f"{path}:{document_hash}:{a}:{b}"),
                    file=path,
                    heading=heading,
                    start_line=bisect.bisect_right(line_starts, a),
                    end_line=bisect.bisect_right(line_starts, b - 1),
                    char_start=a,
                    char_end=b,
                    document_hash=document_hash,
                    text=content,
                )
            )
            if stop == len(offsets):
                break
            at = stop - overlap
    return passages


def snapshot(sources: SourceFiles) -> dict[str, str]:
    return {name: digest(sources.text(name)) for name in sources.list_files()}
