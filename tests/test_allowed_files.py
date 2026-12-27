"""Focused tests for per-question allowed_files retrieval restriction."""

from conftest import ScriptedBrain, TinyEmbedder, make_claim

from rag.pipeline import Pipeline
from rag.retrieval import Retriever
from rag.schemas import Assessment, Draft, Hit, Plan, ReadRequest, Step
from rag.store import Index


def test_retriever_allowed_files_filters_dense_and_bm25(settings):
    (settings.notes_dir / "b.md").write_text("# Billing\nDeploy pool is 99.\n")
    (settings.notes_dir / "c.md").write_text("# Security\nDeploy pool is 100.\n")
    index = Index(settings, TinyEmbedder())
    try:
        index.ingest()
        retriever = Retriever(index)

        # Unrestricted returns from multiple files
        unrestricted_bm25 = retriever.search("deploy", "bm25")
        assert {h.passage.file for h in unrestricted_bm25} >= {"a.md", "b.md", "c.md"}

        # Restricted to {"b.md"} in both dense and bm25
        dense_hits = retriever.search("deploy", "dense", allowed_files={"b.md"})
        bm25_hits = retriever.search("deploy", "bm25", allowed_files={"b.md"})
        hybrid_hits = retriever.search("deploy", "hybrid", allowed_files={"b.md"})

        assert dense_hits and all(h.passage.file == "b.md" for h in dense_hits)
        assert bm25_hits and all(h.passage.file == "b.md" for h in bm25_hits)
        assert hybrid_hits and all(h.passage.file == "b.md" for h in hybrid_hits)
    finally:
        index.close()


async def test_corrective_retrieval_respects_allowed_files(settings, passage):
    (settings.notes_dir / "b.md").write_text("# Other\nSecret deploy info.\n")

    class RecordingRetriever:
        class _Idx:
            def assert_fresh(self):
                pass

        index = _Idx()

        def __init__(self):
            self.allowed_seen = []

        def search(self, query, mode, allowed_files=None):
            self.allowed_seen.append(allowed_files)
            if len(self.allowed_seen) == 1:
                return []
            return [Hit(passage=passage, score=1.0)]

    retriever = RecordingRetriever()
    brain = ScriptedBrain(
        plan=[Plan(steps=[Step(id="s1", question="When deploy?", required_facts=["time"])])],
        assess=[
            Assessment(
                status="missing",
                missing=["time"],
                queries=["03:47"],
                reads=[ReadRequest(file="b.md", start_line=1, limit=5)],
                exact_patterns=["Secret deploy"],
            ),
            Assessment(status="sufficient", findings=[make_claim(passage)]),
        ],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    answer = await Pipeline(settings, retriever, brain).run(
        "When deploy?", mode="full", allowed_files={"a.md"}
    )
    assert answer.status == "answered"
    assert retriever.allowed_seen == [{"a.md"}, {"a.md"}]
    # b.md must NEVER enter evidence even via corrective read_file or grep.
    assert all(p.file == "a.md" for p in answer.evidence)
