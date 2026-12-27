"""Prepare a deterministic 100-question HotpotQA Dev Distractor subset.

Outputs (leaving the original 7,405-record JSON untouched):
  - ``datasets/hotpotqa/corpus_100/*.md``: deduplicated Wikipedia context documents
    (title heading + one sentence per line so ``supporting_facts`` sentence indices
    map deterministically to exact 1-indexed line numbers; zero answers/labels).
  - ``evals/hotpotqa_100.jsonl``: evaluation JSONL compatible with ``rag/evaluation.py``,
    preserving original ``_id``, ``type``, ``level``, ``expected_answer``,
    ``candidate_files`` (the 10 candidate documents), ``gold`` spans, and ``source_hashes``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SOURCE_JSON = Path("datasets/hotpotqa/hotpot_dev_distractor_v1.json")
CORPUS_DIR = Path("datasets/hotpotqa/corpus_100")
OUT_JSONL = Path("evals/hotpotqa_100.jsonl")
LIMIT = 100


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_filename(title: str, used: dict[str, str]) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", title.strip()).strip("._-") or "doc"
    slug = slug[:80]
    candidate = f"{slug}.md"
    if candidate in used and used[candidate] != title:
        short = hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
        candidate = f"{slug}_{short}.md"
    used[candidate] = title
    return candidate


def main() -> None:
    data = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    subset = data[:LIMIT]

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

    title_to_file: dict[str, str] = {}
    used_filenames: dict[str, str] = {}
    file_hashes: dict[str, str] = {}
    file_line_counts: dict[str, int] = {}

    # 1. Deduplicate and write Wikipedia context documents (no answers or labels).
    for row in subset:
        for title, sentences in row["context"]:
            if title in title_to_file:
                continue
            filename = _safe_filename(title, used_filenames)
            title_to_file[title] = filename
            # Line 1: "# <title>", Lines 2..N+1: one sentence per line (0-indexed sent_id -> line sent_id + 2).
            clean_sentences = [s.replace("\r", " ").replace("\n", " ").strip() for s in sentences]
            body = f"# {title}\n" + "\n".join(clean_sentences) + "\n"
            (CORPUS_DIR / filename).write_text(body, encoding="utf-8", newline="\n")
            file_hashes[filename] = _digest(body)
            file_line_counts[filename] = 1 + len(clean_sentences)

    # 2. Build evaluation JSONL with supporting_facts mapped to exact line spans.
    total_supporting_facts = 0
    lines_out: list[str] = []
    for row in subset:
        candidate_files = [title_to_file[title] for title, _ in row["context"]]
        gold = []
        source_hashes: dict[str, str] = {}
        for title, sent_idx in row["supporting_facts"]:
            total_supporting_facts += 1
            fname = title_to_file.get(title)
            if fname is None:
                continue
            line_no = int(sent_idx) + 2
            if 2 <= line_no <= file_line_counts[fname]:
                gold.append({"file": fname, "start_line": line_no, "end_line": line_no})
                source_hashes[fname] = file_hashes[fname]

        record = {
            "id": row["_id"],
            "question": row["question"],
            "expected_answer": row["answer"],
            "type": row["type"],
            "level": row["level"],
            "expected_strategy": "MULTI_HOP",
            "candidate_files": candidate_files,
            "gold": gold,
            "source_hashes": source_hashes,
            "unanswerable": False,
            "expected_statuses": ["answered", "partial"],
        }
        lines_out.append(json.dumps(record, ensure_ascii=False))

    OUT_JSONL.write_text("\n".join(lines_out) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "selected_questions": len(subset),
                "unique_documents": len(title_to_file),
                "supporting_facts": total_supporting_facts,
                "corpus_dir": str(CORPUS_DIR),
                "eval_jsonl": str(OUT_JSONL),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
