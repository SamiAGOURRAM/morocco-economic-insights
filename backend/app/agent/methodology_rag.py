"""Methodology RAG — ChromaDB side-channel over World Bank indicator metadata."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent.parent.parent
CHROMA_PATH = os.environ.get("CHROMA_PATH", ROOT / "data" / "chroma_db")
METHODOLOGY_DATA_PATH = os.environ.get("METHODOLOGY_DATA_PATH", ROOT / "data" / "methodology")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION_NAME = "methodology"


def _get_embed_fn() -> Any:
    """Lazily load sentence-transformers and return an embed function compatible with ChromaDB."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)

    def embed(texts: list[str]) -> list[list[float]]:
        return model.encode(texts, convert_to_numpy=True).tolist()

    embed.dimension = model.get_sentence_embedding_dimension()
    return embed


def _ensure_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    """Create or return the methodology collection."""
    try:
        return client.get_collection(COLLECTION_NAME)
    except chromadb.NotFoundError:
        embed_fn = _get_embed_fn()
        return client.create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            get_or_create=True,
        )


def ingest_methodology(meta_dir: Path | None = None) -> None:
    """Index all JSON metadata files into the methodology ChromaDB collection."""
    meta_dir = Path(meta_dir or METHODOLOGY_DATA_PATH)
    if not meta_dir.exists():
        logger.warning("Methodology directory %s not found, skipping ingestion", meta_dir)
        return

    client = chromadb.PersistentClient(path=str(CHROMA_PATH), settings=Settings(anonymized_telemetry=False))
    collection = _ensure_collection(client)

    embed_fn = _get_embed_fn()

    for json_file in meta_dir.glob("*.json"):
        try:
            meta = json.loads(json_file.read_text(encoding="utf-8"))
            code = meta.get("indicator_code", json_file.stem)
            name = meta.get("name_en", "")
            source = meta.get("source", "")
            topic = meta.get("topic", "")
            notes = meta.get("notes", "")
            comments = meta.get("general_comments", "")

            text = "\n".join(filter(None, [name, source, topic, notes, comments]))
            if not text.strip():
                text = f"Indicator {code}: no metadata available."

            # Check if already ingested (by checking existing IDs)
            try:
                collection.get(ids=[code])
                logger.debug("Already ingested: %s", code)
                continue
            except Exception:
                pass

            embedding = embed_fn([text])[0]
            collection.add(
                ids=[code],
                embeddings=[embedding],
                documents=[text],
                metadatas=[{"indicator_code": code, "name": name}],
            )
            logger.info("Ingested: %s", code)
        except Exception as exc:
            logger.error("Failed to ingest %s: %s", json_file.name, exc)


def search_methodology(query: str, k: int = 5) -> list[dict[str, Any]]:
    """Semantic search over methodology documents. Returns list of DocResult dicts."""
    client = chromadb.PersistentClient(path=str(CHROMA_PATH), settings=Settings(anonymized_telemetry=False))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except chromadb.NotFoundError:
        logger.warning("Methodology collection not found. Run ingestion first.")
        return []

    embed_fn = _get_embed_fn()
    embedding = embed_fn([query])[0]

    results = collection.query(
        query_embeddings=[embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = []
    for i in range(len(results["ids"][0])):
        docs.append(
            {
                "indicator_code": results["ids"][0][i],
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i].get("name", ""),
                "score": 1 - results["distances"][0][i],  # cosine distance → similarity
            }
        )
    return docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_methodology()
    results = search_methodology("How is GDP calculated?")
    for r in results:
        print(r)
