import re
from collections import defaultdict, deque

import pytest

from rag.config import Settings
from rag.schemas import Citation, Claim, Coverage, Verdict, Verification
from rag.tools import SourceFiles


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


class TinyEmbedder:
    dimension = 4
    max_tokens = 256
    tokenizer = Tokenizer()

    def encode(self, texts):
        return [
            [float(t.lower().count(w)) + 0.01 for w in ["deploy", "billing", "security", "pool"]]
            for t in texts
        ]


class ScriptedBrain:
    def __init__(self, **stages):
        self.stages = {k: deque(v) for k, v in stages.items()}
        self.calls = defaultdict(list)

    async def complete(self, stage, output_type, payload, budget, tools=()):
        self.calls[stage].append(payload)
        if stage == "verify" and stage not in self.stages:
            return Verification(
                verdicts=[
                    Verdict(claim_id=c["id"], status="supported", reason="fixture")
                    for c in payload["claims"]
                ]
            )
        if stage == "coverage" and stage not in self.stages:
            return Coverage(complete=True)
        value = self.stages[stage].popleft()
        if callable(value):
            value = value(payload, tools)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, output_type) else output_type.model_validate(value)


@pytest.fixture
def settings(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text(
        "# Operations\nDeploy starts at 03:47 UTC.\nBilling pool is 48.\nTotal ceiling is 200.\n"
    )
    return Settings(notes_dir=notes, index_dir=tmp_path / "index")


@pytest.fixture
def passage(settings):
    return SourceFiles(settings.notes_dir).read_file("a.md", 2, 1)


def make_claim(passage, ident="c1", text="Deploy starts at 03:47 UTC."):
    return Claim(
        id=ident,
        text=text,
        citations=[
            Citation(
                evidence_id=passage.id,
                quote=passage.text.rstrip("\n"),
                start_line=passage.start_line,
                end_line=passage.end_line,
            )
        ],
    )
