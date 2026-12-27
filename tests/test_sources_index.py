import pytest
from conftest import TinyEmbedder, Tokenizer

from rag.ingest import chunk_document
from rag.retrieval import Retriever, reciprocal_rank_fusion, tokenize
from rag.store import Index
from rag.tools import SourceFiles, calculate, digest


def test_chunks_are_exact_bounded_and_stable():
    text = "# Topic\n" + " ".join(f"word{x}" for x in range(80)) + "\n## Next\nLast text."
    chunks = chunk_document("test.md", text, Tokenizer(), 16, 3)
    assert chunks == chunk_document("test.md", text, Tokenizer(), 16, 3)
    for p in chunks:
        assert p.text == text[p.char_start : p.char_end]
        assert len(p.text.split()) <= 16
        assert p.document_hash == digest(text)
        assert p.start_line == text[: p.char_start].count("\n") + 1
        assert p.end_line == text[: p.char_end - 1].count("\n") + 1
    assert "Last text." in chunks[-1].text


def test_source_boundary_and_bounded_read(settings, tmp_path):
    sources = SourceFiles(settings.notes_dir)
    (tmp_path / "outside.md").write_text("outside")
    with pytest.raises(ValueError):
        sources.text("../outside.md")
    link = settings.notes_dir / "link.md"
    outside = tmp_path / "outside.md"
    try:
        link.symlink_to(outside)
        with pytest.raises(ValueError):
            sources.text("link.md")
    except OSError as exc:
        # On Windows without Developer Mode / SeCreateSymbolicLinkPrivilege (WinError 1314),
        # verify the same escaped-path guard via Path.resolve monkeypatch instead of skipping.
        if getattr(exc, "winerror", None) != 1314:
            raise
        from pathlib import Path

        link.write_text("placeholder")
        orig_resolve = Path.resolve

        def fake_resolve(self, *args, **kwargs):
            if self.name == "link.md":
                return outside
            return orig_resolve(self, *args, **kwargs)

        import unittest.mock

        with unittest.mock.patch.object(Path, "resolve", fake_resolve):
            with pytest.raises(ValueError):
                sources.text("link.md")
    with pytest.raises(ValueError):
        sources.read_file("a.md", 1, 151)
    assert "Deploy" in sources.read_file("a.md", 2, 1).text


def test_grep_treats_regex_as_literal(settings):
    assert SourceFiles(settings.notes_dir).grep(".*") == []
    assert len(SourceFiles(settings.notes_dir).grep("03:47")) == 1


def test_rrf_deduplicates_and_rewards_agreement():
    result = reciprocal_rank_fusion([["a", "b", "b"], ["b", "c"]])
    assert result[0][0] == "b"
    assert len(result) == 3
    assert result[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_identifier_tokenization():
    tokens = tokenize("stripe_webhook_5xx_rate core/billing")
    assert "stripe_webhook_5xx_rate" in tokens and "webhook" in tokens and "core/billing" in tokens


@pytest.mark.parametrize(
    "expression", ["__import__('os')", "2**100", "sum([1,2])", "1/0", "True+1"]
)
def test_calculator_rejects_unsafe_or_invalid(expression):
    with pytest.raises((ValueError, ZeroDivisionError)):
        calculate(expression)


def test_calculator_percentage():
    assert calculate("48 / 200 * 100") == pytest.approx(24)


def test_incremental_index_delete_and_staleness(settings):
    index = Index(settings, TinyEmbedder())
    try:
        first = index.ingest()
        assert first["documents"] == 1
        original = [c.id for c in index.chunks]
        assert index.ingest()["updated_documents"] == 0
        assert [c.id for c in index.chunks] == original
        (settings.notes_dir / "b.md").write_text("# Billing\nBilling procedure for refunds.")
        with pytest.raises(ValueError, match="Sources changed"):
            index.assert_fresh()
        assert index.ingest()["updated_documents"] == 1
        assert Retriever(index).search("refunds", "hybrid")
        (settings.notes_dir / "a.md").unlink()
        assert index.ingest()["deleted_documents"] == 1
        assert all(c.file == "b.md" for c in index.chunks)
        points, _ = index.client.scroll(index.collection, limit=100)
        assert len(points) == len(index.chunks)
    finally:
        index.close()


def test_interrupted_index_requires_rebuild(settings):
    index = Index(settings, TinyEmbedder())
    try:
        index.ingest()
        (settings.index_dir / "indexing").write_text("interrupted")
        with pytest.raises(ValueError, match="Interrupted"):
            index.load()
        index.ingest(rebuild=True)
        assert index.load().chunks
    finally:
        index.close()


def test_bm25_does_not_return_zero_overlap(settings):
    index = Index(settings, TinyEmbedder())
    try:
        index.ingest()
        retriever = Retriever(index)
        assert retriever.search("platypus", "bm25") == []
        assert retriever.search("Deploy", "bm25")
    finally:
        index.close()


def test_reranker_controls_final_order(settings):
    class ReverseReranker:
        def score(self, query, texts):
            return list(range(len(texts)))

    (settings.notes_dir / "b.md").write_text("# Deploy\nAnother deploy procedure")
    index = Index(settings, TinyEmbedder())
    try:
        index.ingest()
        retriever = Retriever(index, ReverseReranker())
        original = retriever.search("deploy", "hybrid")
        reranked = retriever.search("deploy", "rerank")
        assert len(original) > 1
        assert reranked[0].passage.id == original[-1].passage.id
    finally:
        index.close()


def test_source_update_removes_old_vectors(settings):
    index = Index(settings, TinyEmbedder())
    try:
        index.ingest()
        old_ids = {c.id for c in index.chunks}
        (settings.notes_dir / "a.md").write_text("# Updated\nA changed billing procedure")
        index.ingest()
        assert not old_ids.intersection(c.id for c in index.chunks)
        points, _ = index.client.scroll(index.collection, limit=100)
        assert {p.payload["chunk_id"] for p in points} == {c.id for c in index.chunks}
    finally:
        index.close()
