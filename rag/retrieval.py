import re

from rank_bm25 import BM25Okapi

from .schemas import Hit


def tokenize(text: str) -> list[str]:
    # Keep whole identifiers AND their parts: an error code should be searchable either way.
    whole = re.findall(r"[\w]+(?:[./:-][\w]+)*", text.casefold())
    parts = re.findall(r"[a-z0-9]+", text.casefold())
    return whole + parts


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    if k < 1:
        raise ValueError("RRF k must be positive")
    scores = {}
    for ranking in rankings:
        for rank, ident in enumerate(dict.fromkeys(ranking), 1):
            scores[ident] = scores.get(ident, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class Retriever:
    def __init__(self, index, reranker=None):
        self.index = index
        self.settings = index.settings
        self.reranker = reranker
        self.by_id = {c.id: c for c in index.chunks}
        self.ids = list(self.by_id)
        self.bm25 = BM25Okapi(
            [tokenize(self.by_id[i].heading + " " + self.by_id[i].text) for i in self.ids]
        )
        # Keep common-only matches searchable even in tiny corpora with negative IDF.
        self.bm25.idf = {t: max(v, 1e-6) for t, v in self.bm25.idf.items()}

    def search(
        self,
        query: str,
        mode: str = "full",
        limit: int | None = None,
        allowed_files: set[str] | None = None,
    ) -> list[Hit]:
        if mode not in {"dense", "bm25", "hybrid", "rerank", "full"}:
            raise ValueError("Unknown retrieval mode")
        if not query.strip() or len(query) > 3000:
            raise ValueError("Query must contain 1–3000 characters")
        allowed = (
            {f.replace("\\", "/").strip() for f in allowed_files}
            if allowed_files is not None
            else None
        )
        k = self.settings.retrieval_k
        if mode == "bm25":
            dense = []
        elif allowed is not None:
            pool_k = min(len(self.ids), max(k * 5, 100)) if self.ids else k
            dense = [
                i for i in self.index.dense(query, pool_k) if self.by_id[i].file in allowed
            ][:k]
        else:
            dense = self.index.dense(query, k)
        scores = self.bm25.get_scores(tokenize(query)) if mode != "dense" else []
        # Do not fill a no-match lexical query with arbitrary zero-score passages.
        lexical = sorted(
            (
                (i, float(s))
                for i, s in zip(self.ids, scores, strict=mode != "dense")
                if s > 0 and (allowed is None or self.by_id[i].file in allowed)
            ),
            key=lambda x: (-x[1], x[0]),
        )[:k]
        bm25 = [i for i, _ in lexical]
        ranks = [dense] if mode == "dense" else [bm25] if mode == "bm25" else [dense, bm25]
        fused = reciprocal_rank_fusion(ranks, self.settings.rrf_k)[:k]
        dr = {i: n for n, i in enumerate(dense, 1)}
        br = {i: n for n, i in enumerate(bm25, 1)}
        hits = [
            Hit(passage=self.by_id[i], score=s, dense_rank=dr.get(i), bm25_rank=br.get(i))
            for i, s in fused
        ]
        if mode in {"full", "rerank"} and hits:
            if self.reranker is None:
                raise ValueError("Reranker is required for this mode")
            values = self.reranker.score(query, [h.passage.text for h in hits])
            for hit, value in zip(hits, values, strict=True):
                hit.rerank_score = value
            hits.sort(key=lambda h: (-h.rerank_score, h.passage.id))
        return hits[: limit or self.settings.rerank_k]
