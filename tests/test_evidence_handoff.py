"""Focused tests for verified evidence ledger handoff from resolve() to synthesize."""

from conftest import ScriptedBrain, make_claim

from rag.pipeline import Pipeline
from rag.schemas import Assessment, Citation, Claim, Draft, Hit, Plan, Step
from rag.tools import SourceFiles


class _FakeIndex:
    def assert_fresh(self):
        pass


class _FakeRetriever:
    index = _FakeIndex()

    def __init__(self, *batches):
        self.batches = list(batches)

    def search(self, query, mode):
        return self.batches.pop(0) if self.batches else []


async def test_verified_evidence_ledger_preserves_all_steps_and_excludes_distractors(settings):
    (settings.notes_dir / "b.md").write_text("# Second\nSecond prerequisite fact.\n")
    (settings.notes_dir / "distractor.md").write_text("# Noise\nUnrelated distractor text.\n")
    sources = SourceFiles(settings.notes_dir)
    p1 = sources.read_file("a.md", 2, 1)
    p2 = sources.read_file("b.md", 2, 1)
    noise = sources.read_file("distractor.md", 2, 1)

    c1 = make_claim(p1, ident="f1", text="Deploy starts at 03:47 UTC.")
    c2 = Claim(
        id="f2",
        text="Second prerequisite fact.",
        citations=[
            Citation(
                evidence_id=p2.id,
                quote=p2.text.rstrip("\n"),
                start_line=p2.start_line,
                end_line=p2.end_line,
            )
        ],
    )
    query_plan = Plan(
        steps=[
            Step(id="s1", question="First fact", required_facts=["first"]),
            Step(id="s2", question="Second fact using {{s1}}", depends_on=["s1"], required_facts=["second"]),
        ]
    )
    brain = ScriptedBrain(
        plan=[query_plan],
        assess=[
            Assessment(status="sufficient", findings=[c1]),
            Assessment(status="sufficient", findings=[c2]),
        ],
        synthesize=[Draft(claims=[c1, c2])],
    )
    retriever = _FakeRetriever(
        [Hit(passage=p1, score=1.0), Hit(passage=noise, score=0.9)],
        [Hit(passage=p2, score=1.0), Hit(passage=noise, score=0.8)],
    )
    answer = await Pipeline(settings, retriever, brain).run("Both facts?")
    assert answer.status == "answered"

    synth_payload = brain.calls["synthesize"][0]
    ledger = synth_payload["verified_evidence_ledger"]
    # Both verified step findings & IDs preserved with exact provenance.
    assert ledger["verified_evidence_ids"] == [p1.id, p2.id]
    assert [f["step_id"] for f in ledger["verified_findings"]] == ["s1", "s2"]
    assert ledger["verified_findings"][0]["citations"][0]["quote"] == c1.citations[0].quote
    assert ledger["verified_findings"][1]["citations"][0]["quote"] == c2.citations[0].quote
    # Unverified distractor MUST NOT be promoted into verified_evidence_ledger.
    assert noise.id not in ledger["verified_evidence_ids"]
