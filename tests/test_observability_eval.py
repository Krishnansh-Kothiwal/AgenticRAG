"""Tests for v2 evaluation metrics, routing comparison, dataset integrity, and UI safety."""

import json
from pathlib import Path

import httpx
import pytest
from conftest import ScriptedBrain, TinyEmbedder, make_claim

from rag.evaluation import compare_routing_policies, evaluate, ranking_metrics
from rag.providers.prism import PrismClient
from rag.retrieval import Retriever
from rag.schemas import Assessment, Draft, Hit, RouteDecisionOutput
from rag.store import Index


def test_v2_dataset_exists_and_preserves_v1_dataset():
    v1 = Path("evals/questions.jsonl")
    v2 = Path("evals/v2_questions.jsonl")
    assert v1.exists() and v2.exists()
    v1_rows = [json.loads(line) for line in v1.read_text(encoding="utf-8").splitlines() if line.strip()]
    v2_rows = [json.loads(line) for line in v2.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(v1_rows) == 21
    categories = {row["category"] for row in v2_rows}
    assert {
        "direct",
        "single_hop",
        "multi_hop",
        "conflict",
        "missing",
        "mcp_failure",
        "mcp_git",
        "verification_failure",
    }.issubset(categories)


def test_ranking_metrics_includes_precision_and_context_relevance(passage):
    gold = [{"file": passage.file, "start_line": 2, "end_line": 2}]
    other = passage.model_copy(update={"id": "other", "file": "other.md"})
    result = ranking_metrics(
        [Hit(passage=passage, score=1.0), Hit(passage=other, score=0.5)], gold
    )
    assert result["required_span_recall@6"] == 1.0
    assert result["retrieval_precision@6"] == pytest.approx(0.5)
    assert result["context_relevance@6"] == pytest.approx(0.5)


async def test_compare_routing_policies_mocked(settings, tmp_path):
    ds = tmp_path / "routing.jsonl"
    ds.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "question": "What is 2+2?", "expected_strategy": "DIRECT"}),
                json.dumps({"id": "q2", "question": "When deploy?", "expected_strategy": "SINGLE_HOP"}),
                json.dumps({"id": "q3", "question": "Compare A and B", "expected_strategy": "MULTI_HOP"}),
            ]
        ),
        encoding="utf-8",
    )
    settings.allow_direct_answers = True
    settings.enable_prism = True
    settings.prism_api_key = "mock-sarvam-key"

    def prism_handler(request):
        q = json.loads(request.content)["state"]
        opt = "DIRECT" if "2+2" in q else "SINGLE_HOP" if "deploy" in q else "MULTI_HOP"
        return httpx.Response(
            200,
            json={
                "model": "sarvam-prism",
                "answers": {
                    "strategy": {
                        "type": "choice",
                        "probabilities": {opt: 0.9},
                        "top_option": opt,
                        "confidence": 0.9,
                    }
                },
            },
        )

    brain = ScriptedBrain(
        route=[
            RouteDecisionOutput(strategy="SINGLE_HOP", confidence=0.7, reason="conservative"),
            RouteDecisionOutput(strategy="SINGLE_HOP", confidence=0.8, reason="lookup"),
            RouteDecisionOutput(strategy="MULTI_HOP", confidence=0.85, reason="compare"),
        ]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(prism_handler)) as client:
        prism = PrismClient(settings, http_client=client)
        report = await compare_routing_policies(
            ds, settings, brain, prism_client=prism, execution_mode="mocked"
        )

    assert report["execution_mode"] == "mocked"
    assert report["summary"]["deepseek_only"]["policy_accuracy"] == pytest.approx(2 / 3)
    assert report["summary"]["prism_with_deepseek_fallback"]["policy_accuracy"] == pytest.approx(1.0)
    assert report["summary"]["prism_with_deepseek_fallback"]["fallback_rate"] == 0.0


async def test_evaluate_adaptive_mode_labels_mocked_execution(settings, tmp_path):
    idx = Index(settings, TinyEmbedder())
    try:
        idx.ingest()

        class _FakeReranker:
            def score(self, query, texts):
                return [float(len(texts) - i) for i in range(len(texts))]

        retriever = Retriever(idx, _FakeReranker())
        p = idx.chunks[0]
        ds = tmp_path / "eval.jsonl"
        ds.write_text(
            json.dumps(
                {
                    "id": "t1",
                    "question": "When does deploy start?",
                    "expected_strategy": "SINGLE_HOP",
                    "gold": [{"file": p.file, "start_line": p.start_line, "end_line": p.end_line}],
                    "keywords": [["03:47"]],
                    "unanswerable": False,
                    "expected_statuses": ["answered", "insufficient_evidence"],
                }
            ),
            encoding="utf-8",
        )
        brain = ScriptedBrain(
            route=[RouteDecisionOutput(strategy="SINGLE_HOP", confidence=0.9, reason="lookup")],
            assess=[Assessment(status="sufficient", findings=[make_claim(p)])],
            synthesize=[Draft(claims=[make_claim(p)])],
        )
        report = await evaluate(
            ds, retriever, settings, brain=brain, modes=["adaptive"], execution_mode="mocked"
        )
        assert report["execution_mode"] == "mocked"
        assert report["summary"]["adaptive"]["policy_accuracy"] == 1.0
        assert "mean_estimated_cost_usd" in report["summary"]["adaptive"]
    finally:
        idx.close()


def test_streamlit_observability_and_security_invariants():
    src = Path("streamlit_app.py").read_text(encoding="utf-8")
    assert "os.environ[" not in src
    assert "value=default_key" not in src
    assert "include_secrets=False" in src
    assert "Credential Mode" in src
    assert "BYOK" in src
    assert "Claim Verification & Rejected Claims" in src
    assert "MCP Tool Calls" in src
    assert "Documents & Indexing" in src
    assert "redact_secrets" in src
