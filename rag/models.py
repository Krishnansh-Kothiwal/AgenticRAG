"""Lazy ML loading keeps tests and source tools usable without model downloads."""

import threading


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.tokenizer = self.model.tokenizer
        self.max_tokens = self.model.max_seq_length
        get_dimension = getattr(self.model, "get_embedding_dimension", None)
        self.dimension = (
            get_dimension() if get_dimension else self.model.get_sentence_embedding_dimension()
        )
        self.lock = threading.Lock()

    def encode(self, texts: list[str]) -> list[list[float]]:
        with self.lock:
            return self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ).tolist()


class Reranker:
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=512)
        self.lock = threading.Lock()

    def score(self, query: str, texts: list[str]) -> list[float]:
        # Explicitly allocate a query budget; never silently truncate a passage.
        tokenizer = self.model.tokenizer
        query_ids = tokenizer.encode(query, add_special_tokens=False)[:96]
        query = tokenizer.decode(query_ids, skip_special_tokens=True)
        with self.lock:
            pairs = [(query, text) for text in texts]
            if any(len(tokenizer.encode(q, t, add_special_tokens=True)) > 512 for q, t in pairs):
                raise ValueError("Passage exceeds reranker context; rebuild with smaller chunks")
            return [float(x) for x in self.model.predict(pairs, show_progress_bar=False)]
