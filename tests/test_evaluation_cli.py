from rag.cli import main
from rag.evaluation import keyword_coverage, ranking_metrics
from rag.schemas import Hit


def test_no_gold_is_not_a_perfect_retrieval_score():
    assert ranking_metrics([], []) is None


def test_retrieval_requires_all_gold_spans(passage):
    gold = [
        {"file": passage.file, "start_line": 2, "end_line": 2},
        {"file": passage.file, "start_line": 9, "end_line": 9},
    ]
    result = ranking_metrics([Hit(passage=passage, score=1)], gold)
    assert result["required_span_recall@6"] == 0.5
    assert result["mrr@6"] == 1


def test_keyword_metric_is_literal():
    assert keyword_coverage("billing is 24%", [["billing"], ["24", "twenty-four"]]) == 1


def test_doctor_does_not_need_key_or_models(monkeypatch, capsys):
    monkeypatch.setattr("rag.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_SUBSCRIPTION_KEY", raising=False)
    assert main(["doctor"]) == 0
    assert '"gemini_key_configured": false' in capsys.readouterr().out


def test_missing_key_fails_before_model_download(monkeypatch, capsys):
    monkeypatch.setattr("rag.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_SUBSCRIPTION_KEY", raising=False)
    assert main(["ask", "test"]) == 2
    assert "Set GEMINI_API_KEY" in capsys.readouterr().err
