"""Tests for adaptive retrieval-policy routing and Answer direct/grounded schema invariants."""

import pytest
from conftest import ScriptedBrain, make_claim

from rag.pipeline import Pipeline
from rag.schemas import (
    Answer,
    Assessment,
    DirectAnswer,
    Draft,
    Hit,
    Plan,
    RouteDecisionOutput,
    Step,
)


class FakeIndex:
    def assert_fresh(self):
        pass


class FakeRetriever:
    index = FakeIndex()

    def __init__(self, *batches):
        self.batches = list(batches)
        self.modes = []
        self.queries = []

    def search(self, query, mode):
        self.queries.append(query)
        self.modes.append(mode)
        return self.batches.pop(0) if self.batches else []


def test_answer_validator_enforces_direct_and_grounded_consistency(passage):
    # Valid direct answer
    ok = Answer(
        question="2+2?",
        status="direct",
        strategy="direct",
        direct_answer="4",
        claims=[],
        evidence=[],
    )
    assert ok.status == "direct"

    # status='direct' with claims must fail
    with pytest.raises(ValueError, match="verified claims"):
        Answer(
            question="2+2?",
            status="direct",
            strategy="direct",
            direct_answer="4",
            claims=[make_claim(passage)],
        )

    # status='direct' with wrong strategy must fail
    with pytest.raises(ValueError, match="strategy='direct'"):
        Answer(
            question="2+2?",
            status="direct",
            strategy="single_hop",
            direct_answer="4",
        )

    # Grounded answer with direct_answer populated must fail
    with pytest.raises(ValueError, match="direct_answer must be None"):
        Answer(
            question="When?",
            status="answered",
            strategy="single_hop",
            direct_answer="nope",
            claims=[make_claim(passage)],
            evidence=[passage],
        )

    # status='answered' with zero claims must fail
    with pytest.raises(ValueError, match="at least one verified claim"):
        Answer(question="When?", status="answered", strategy="single_hop", claims=[])


async def test_direct_blocked_when_allow_direct_answers_is_false(settings, passage):
    assert settings.allow_direct_answers is False
    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="DIRECT", confidence=0.95, reason="general math")],
        assess=[Assessment(status="sufficient", findings=[make_claim(passage)])],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    retriever = FakeRetriever([Hit(passage=passage, score=1.0)])
    answer = await Pipeline(settings, retriever, brain).run("What is 2+2?", mode="adaptive")

    assert answer.strategy == "single_hop"
    assert answer.status == "answered"
    assert answer.direct_answer is None
    assert answer.policy_decision["strategy"] == "SINGLE_HOP"
    assert "DIRECT disabled" in answer.policy_decision["reason"]
    assert retriever.modes == ["rerank"]


async def test_direct_allowed_returns_direct_answer_without_fake_citations(settings):
    settings.allow_direct_answers = True
    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="DIRECT", confidence=0.98, reason="basic arithmetic")],
        direct=[DirectAnswer(answer="2 + 2 equals 4.", caveats=[])],
    )
    retriever = FakeRetriever()
    answer = await Pipeline(settings, retriever, brain).run("What is 2+2?", mode="adaptive")

    assert answer.status == "direct"
    assert answer.strategy == "direct"
    assert answer.direct_answer == "2 + 2 equals 4."
    assert answer.claims == []
    assert answer.evidence == []
    assert retriever.queries == []
    assert any(ev["event"] == "policy" for ev in answer.trace)
    assert any(ev["event"] == "direct_answer" for ev in answer.trace)


async def test_adaptive_single_hop_skips_planner_and_correction(settings, passage):
    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="SINGLE_HOP", confidence=0.88, reason="one lookup")],
        assess=[Assessment(status="missing", missing=["time"], queries=["should not run"])],
        synthesize=[Draft(claims=[])],
    )
    retriever = FakeRetriever([Hit(passage=passage, score=1.0)])
    answer = await Pipeline(settings, retriever, brain).run("When is deploy?", mode="adaptive")

    assert answer.strategy == "single_hop"
    assert "plan" not in brain.calls
    assert len(retriever.queries) == 1
    assert retriever.modes == ["rerank"]


async def test_adaptive_multi_hop_runs_planner_and_correction(settings, passage):
    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="MULTI_HOP", confidence=0.91, reason="two docs")],
        plan=[Plan(steps=[Step(id="s1", question="When is deploy?", required_facts=["time"])])],
        assess=[
            Assessment(status="missing", missing=["time"], queries=["heavy-deploy 03:47"]),
            Assessment(status="sufficient", findings=[make_claim(passage)]),
        ],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    retriever = FakeRetriever([], [Hit(passage=passage, score=1.0)])
    answer = await Pipeline(settings, retriever, brain).run("Why 03:47?", mode="adaptive")

    assert answer.strategy == "multi_hop"
    assert answer.status == "answered"
    assert len(brain.calls["plan"]) == 1
    assert retriever.queries == ["When is deploy?", "heavy-deploy 03:47"]
    assert any(ev["event"] == "policy" for ev in answer.trace)
    assert any(ev["event"] == "verification" for ev in answer.trace)


async def test_byok_missing_sarvam_key_falls_back_to_deepseek_router_path(settings, passage):
    settings.credential_mode = "byok"
    settings.enable_prism = True
    settings.sarvam_api_key = ""
    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="SINGLE_HOP", confidence=0.85, reason="lookup")],
        assess=[Assessment(status="sufficient", findings=[make_claim(passage)])],
        synthesize=[Draft(claims=[make_claim(passage)])],
    )
    retriever = FakeRetriever([Hit(passage=passage, score=1.0)])
    answer = await Pipeline(settings, retriever, brain).run("When is deploy?", mode="adaptive")

    assert answer.policy_decision["source"] == "deepseek"
    assert answer.policy_decision["fallback_used"] is True
    assert answer.policy_decision["fallback_reason"] == "prism_key_missing_byok"
