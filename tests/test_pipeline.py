import pytest
from conftest import ScriptedBrain, make_claim

from rag.llm import Budget
from rag.pipeline import Pipeline
from rag.schemas import Assessment, Coverage, Draft, Hit, Plan, Step


class FakeIndex:
    def assert_fresh(self):
        pass


class FakeRetriever:
    index = FakeIndex()

    def __init__(self, *batches):
        self.batches = list(batches)
        self.queries = []

    def search(self, query, mode):
        self.queries.append(query)
        return self.batches.pop(0) if self.batches else []


def plan(*steps):
    return Plan(
        steps=list(steps) or [Step(id="s1", question="When is deploy?", required_facts=["time"])]
    )


def sufficient(p):
    return Assessment(status="sufficient", findings=[make_claim(p)])


@pytest.mark.parametrize(
    "steps",
    [
        [{"id": "a", "question": "x", "required_facts": ["x"], "depends_on": ["b"]}],
        [{"id": "a", "question": "x", "required_facts": ["x"], "depends_on": ["a"]}],
        [
            {"id": "a", "question": "x", "required_facts": ["x"], "depends_on": ["b"]},
            {"id": "b", "question": "x", "required_facts": ["x"], "depends_on": ["a"]},
        ],
    ],
)
def test_invalid_dependency_graph_rejected(steps):
    with pytest.raises(ValueError):
        Plan(steps=steps)


async def test_successful_pipeline(settings, passage):
    brain = ScriptedBrain(
        plan=[plan()],
        assess=[sufficient(passage)],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    answer = await Pipeline(settings, FakeRetriever([Hit(passage=passage, score=1)]), brain).run(
        "When is deploy?"
    )
    assert answer.status == "answered"
    assert answer.claims[0].text == "Deploy starts at 03:47 UTC."
    assert len(brain.calls["verify"]) == 2


async def test_missing_evidence_abstains_and_stops(settings):
    brain = ScriptedBrain(
        plan=[plan()],
        assess=[
            Assessment(status="missing", missing=["time"], queries=["deploy time"]),
            Assessment(status="missing", missing=["time"]),
        ],
        synthesize=[Draft(claims=[])],
    )
    retriever = FakeRetriever([], [])
    answer = await Pipeline(settings, retriever, brain).run("When is deploy?")
    assert answer.status == "insufficient_evidence"
    assert len(retriever.queries) <= 2


async def test_corrective_query_recovers_missing_evidence(settings, passage):
    brain = ScriptedBrain(
        plan=[plan()],
        assess=[
            Assessment(status="missing", missing=["time"], queries=["heavy-deploy 03:47"]),
            sufficient(passage),
        ],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    retriever = FakeRetriever([], [Hit(passage=passage, score=1)])
    answer = await Pipeline(settings, retriever, brain).run("When is deploy?")
    assert answer.status == "answered"
    assert retriever.queries == ["When is deploy?", "heavy-deploy 03:47"]


async def test_unresolved_dependency_blocks_downstream(settings):
    query_plan = plan(
        Step(id="s1", question="Unknown entity", required_facts=["entity"]),
        Step(id="s2", question="Owner of {{s1}}", depends_on=["s1"], required_facts=["owner"]),
    )
    brain = ScriptedBrain(
        plan=[query_plan],
        assess=[Assessment(status="missing", queries=["Unknown entity"])],
        synthesize=[Draft(claims=[])],
    )
    retriever = FakeRetriever([])
    answer = await Pipeline(settings, retriever, brain).run("Who owns it?")
    assert answer.steps[1].status == "blocked"
    assert len(retriever.queries) == 1


async def test_dependencies_use_only_verified_findings(settings, passage):
    query_plan = plan(
        Step(id="s1", question="When deploy?", required_facts=["time"]),
        Step(id="s2", question="Explain {{s1}}", depends_on=["s1"], required_facts=["explanation"]),
    )
    brain = ScriptedBrain(
        plan=[query_plan],
        assess=[sufficient(passage), sufficient(passage)],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    retriever = FakeRetriever([Hit(passage=passage, score=1)], [Hit(passage=passage, score=1)])
    answer = await Pipeline(settings, retriever, brain).run("Explain deploy")
    assert answer.status == "answered"
    assert retriever.queries[1] == "Explain Deploy starts at 03:47 UTC."


async def test_coverage_prevents_false_complete_answer(settings, passage):
    brain = ScriptedBrain(
        plan=[plan()],
        assess=[sufficient(passage)],
        synthesize=[Draft(claims=[make_claim(passage)])],
        coverage=[Coverage(complete=False, missing_requirements=["Who owns deploy?"])],
    )
    answer = await Pipeline(settings, FakeRetriever([Hit(passage=passage, score=1)]), brain).run(
        "When and who?"
    )
    assert answer.status == "partial"
    assert "Who owns deploy?" in answer.missing


async def test_conflict_does_not_resolve_dependency(settings, passage):
    brain = ScriptedBrain(
        plan=[plan()],
        assess=[
            Assessment(
                status="conflicting",
                findings=[make_claim(passage)],
                conflicts=["Other document says 04:00"],
                queries=["When is deploy?"],
            )
        ],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    answer = await Pipeline(settings, FakeRetriever([Hit(passage=passage, score=1)]), brain).run(
        "When is deploy?"
    )
    assert answer.status == "partial"
    assert answer.steps[0].status == "conflicting"


async def test_fabricated_final_quote_never_escapes(settings, passage):
    bad = make_claim(passage)
    bad.citations[0].quote = "invented quote"
    brain = ScriptedBrain(
        plan=[plan()],
        assess=[sufficient(passage)],
        synthesize=[Draft(claims=[bad]), Draft(claims=[bad])],
    )
    answer = await Pipeline(settings, FakeRetriever([Hit(passage=passage, score=1)]), brain).run(
        "When is deploy?"
    )
    assert answer.status == "insufficient_evidence" and not answer.claims


async def test_operational_error_is_not_evidence_abstention(settings):
    brain = ScriptedBrain(plan=[RuntimeError("fake outage")])
    answer = await Pipeline(settings, FakeRetriever(), brain).run("Question")
    assert answer.status == "error" and "fake outage" not in answer.error


async def test_calculation_provenance_and_result(settings):
    from rag.schemas import Citation, Claim
    from rag.tools import SourceFiles

    source = SourceFiles(settings.notes_dir).read_file("a.md", 3, 2)

    def synthesize(payload, tools):
        computed = tools[0]("48 / 200 * 100", [source.id])
        return {
            "claims": [
                {
                    "id": "ratio",
                    "text": "Billing uses 24% of the total ceiling.",
                    "citations": [
                        {
                            "evidence_id": computed["id"],
                            "quote": computed["text"],
                            "start_line": 1,
                            "end_line": 1,
                        }
                    ],
                }
            ]
        }

    claim = Claim(
        id="inputs",
        text="Billing has 48 of 200 connections.",
        citations=[Citation(evidence_id=source.id, quote=source.text, start_line=3, end_line=4)],
    )
    brain = ScriptedBrain(
        plan=[plan()],
        assess=[Assessment(status="sufficient", findings=[claim])],
        synthesize=[synthesize],
    )
    answer = await Pipeline(settings, FakeRetriever([Hit(passage=source, score=1)]), brain).run(
        "What percentage?"
    )
    assert answer.status == "answered"
    assert len(answer.evidence) == 2
    assert any(p.kind == "calculation" and "24.0" in p.text for p in answer.evidence)


def test_expired_budget(settings):
    budget = Budget(settings, started=0)
    with pytest.raises(RuntimeError, match="time budget"):
        budget.remaining()


def test_context_prioritizes_verified_then_new_evidence(settings, passage):
    other = passage.model_copy(update={"id": "newer", "text": "new evidence"})
    controller = Pipeline(settings, FakeRetriever(), ScriptedBrain())
    packet = controller.packet({passage.id: passage, other.id: other})
    assert packet[0]["id"] == other.id
    preferred = controller.packet({passage.id: passage, other.id: other}, [passage.id])
    assert preferred[0]["id"] == passage.id
