"""Persistent local Qdrant plus a versioned manifest shared by both retrieval legs."""

import json
import os
import uuid

from qdrant_client import QdrantClient, models

from .config import Settings
from .ingest import chunk_document, snapshot
from .schemas import Passage
from .tools import SourceFiles


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class Index:
    collection = "passages"

    def __init__(self, settings: Settings, embedder):
        self.settings = settings
        self.embedder = embedder
        self.sources = SourceFiles(settings.notes_dir, settings.max_file_bytes)
        self.path = settings.index_dir
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.path / "qdrant"))
        self.chunks: list[Passage] = []
        self.manifest = {}

    def close(self):
        self.client.close()

    def _config(self):
        return {
            "schema": 1,
            "embedding_model": self.settings.embedding_model,
            "dimension": self.embedder.dimension,
            "chunk_tokens": min(self.settings.chunk_tokens, self.embedder.max_tokens - 8),
            "overlap": self.settings.overlap_tokens,
            "source_root": str(self.settings.notes_dir),
        }

    def load(self):
        if (self.path / "indexing").exists():
            raise ValueError("Interrupted indexing detected; run rag ingest --rebuild")
        manifest_path = self.path / "manifest.json"
        if not manifest_path.exists():
            raise ValueError("No index found; run rag ingest first")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest["config"] != self._config():
            raise ValueError("Index configuration changed; run rag ingest --rebuild")
        self.chunks = [Passage.model_validate(x) for x in self.manifest["chunks"]]
        self.assert_fresh()
        return self

    def assert_fresh(self):
        if snapshot(self.sources) != self.manifest.get("documents", {}):
            raise ValueError("Sources changed since indexing; run rag ingest")

    def ingest(self, rebuild: bool = False) -> dict:
        marker = self.path / "indexing"
        manifest_path = self.path / "manifest.json"
        if marker.exists() and not rebuild:
            raise ValueError("Interrupted indexing detected; run rag ingest --rebuild")
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        config = self._config()
        if previous and previous.get("config") != config and not rebuild:
            raise ValueError("Index configuration changed; use --rebuild")
        documents = snapshot(self.sources)
        if not documents:
            raise ValueError("No Markdown sources found")
        old_chunks = [Passage.model_validate(x) for x in previous.get("chunks", [])]
        changed = {
            p for p, h in documents.items() if rebuild or previous.get("documents", {}).get(p) != h
        }
        removed = set(previous.get("documents", {})) - documents.keys()
        chunks = [] if rebuild else [c for c in old_chunks if c.file not in changed | removed]
        added = []
        for name in sorted(changed):
            added.extend(
                chunk_document(
                    name,
                    self.sources.text(name),
                    self.embedder.tokenizer,
                    config["chunk_tokens"],
                    config["overlap"],
                )
            )
        chunks.extend(added)
        if not chunks:
            raise ValueError("Sources contain no searchable text")
        # Mark before any mutation; an interrupted write must never look like a valid snapshot.
        marker.write_text("Index update in progress", encoding="utf-8")
        if rebuild and self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=self.embedder.dimension, distance=models.Distance.COSINE
                ),
            )
            # Missing collection recovery requires every passage, including unchanged files.
            added = chunks
        obsolete = [point_id(c.id) for c in old_chunks if c.file in changed | removed]
        if obsolete and not rebuild:
            self.client.delete(self.collection, models.PointIdsList(points=obsolete), wait=True)
        for at in range(0, len(added), 64):
            batch = added[at : at + 64]
            vectors = self.embedder.encode([c.text for c in batch])
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=point_id(c.id), vector=v, payload={"chunk_id": c.id})
                    for c, v in zip(batch, vectors, strict=True)
                ],
                wait=True,
            )
        if snapshot(self.sources) != documents:
            raise ValueError("Sources changed during indexing; rerun with --rebuild")
        self.manifest = {
            "config": config,
            "documents": documents,
            "chunks": [c.model_dump() for c in chunks],
        }
        temp = self.path / "manifest.tmp"
        temp.write_text(json.dumps(self.manifest, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, manifest_path)
        marker.unlink()
        self.chunks = chunks
        return {
            "documents": len(documents),
            "chunks": len(chunks),
            "updated_documents": len(changed),
            "deleted_documents": len(removed),
        }

    def dense(self, query: str, limit: int) -> list[str]:
        vector = self.embedder.encode([query])[0]
        result = self.client.query_points(
            self.collection, query=vector, limit=limit, with_payload=True
        )
        return [p.payload["chunk_id"] for p in result.points]
