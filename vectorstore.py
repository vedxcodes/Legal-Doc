import os
import time
import uuid
from typing import List, Dict, Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


load_dotenv()

MODEL_NAME = os.getenv("SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "my_documents")
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip() or None
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_storage")

DEFAULT_MAX_BYTES = int(os.getenv("QDRANT_MAX_BYTES", "15000"))
MIN_MAX_BYTES = 2000
MAX_RETRIES = 5
BATCH_SIZE = 256

_embedder = SentenceTransformer(MODEL_NAME)

if QDRANT_URL:
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
else:
    client = QdrantClient(path=QDRANT_PATH)

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=_embedder.get_sentence_embedding_dimension(),
            distance=models.Distance.COSINE,
        ),
    )


def _split_text_by_bytes(text: str, max_bytes: int = DEFAULT_MAX_BYTES) -> List[str]:
    if not text:
        return []
    words = text.split()
    chunks = []
    cur_words = []
    cur_bytes = 0
    for w in words:
        w_bytes = len((w + " ").encode("utf-8"))
        if cur_words and (cur_bytes + w_bytes > max_bytes):
            chunks.append(" ".join(cur_words).strip())
            cur_words = [w]
            cur_bytes = w_bytes
        else:
            cur_words.append(w)
            cur_bytes += w_bytes
    if cur_words:
        chunks.append(" ".join(cur_words).strip())
    return [c for c in chunks if c]


def _embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    embs = _embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return [e.tolist() for e in embs]


def _delete_existing_docid(doc_id: str) -> None:
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=doc_id),
                )
            ]
        ),
        wait=True,
    )


def add_to_index(text_chunks: List[str], doc_id: str, upsert: bool = True) -> Dict[str, Any]:
    if isinstance(text_chunks, str):
        text_chunks = [text_chunks]
    if upsert:
        _delete_existing_docid(doc_id)

    max_bytes = DEFAULT_MAX_BYTES
    attempts = 0

    def prepare_safe_chunks(chunks: List[str], mb: int) -> List[str]:
        safe = []
        for t in chunks:
            if t:
                safe.extend(_split_text_by_bytes(t, max_bytes=mb))
        return safe

    last_exception = None
    while attempts < MAX_RETRIES and max_bytes >= MIN_MAX_BYTES:
        attempts += 1
        safe_chunks = prepare_safe_chunks(text_chunks, max_bytes)
        if not safe_chunks:
            return {"added": 0, "attempts": attempts, "used_max_bytes": max_bytes}

        try:
            total_added = 0
            for start in range(0, len(safe_chunks), BATCH_SIZE):
                batch = safe_chunks[start:start + BATCH_SIZE]
                embeddings = _embed_texts(batch)
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}_{start + i}")),
                        vector=embeddings[i],
                        payload={
                            "doc_id": doc_id,
                            "chunk_index": start + i,
                            "text": text,
                        },
                    )
                    for i, text in enumerate(batch)
                ]
                client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=points,
                    wait=True,
                )
                total_added += len(batch)

            return {
                "added": total_added,
                "attempts": attempts,
                "used_max_bytes": max_bytes,
                "batches": (len(safe_chunks) + BATCH_SIZE - 1) // BATCH_SIZE,
            }

        except Exception as e:
            last_exception = e
            err_str = str(e).lower()
            if any(marker in err_str for marker in ("quota exceeded", "document size", "payload size")):
                new_max = max(max_bytes // 2, MIN_MAX_BYTES)
                if new_max >= max_bytes:
                    break
                max_bytes = new_max
                time.sleep(0.5)
                continue
            raise

    if last_exception:
        raise last_exception
    raise RuntimeError(f"Failed to add document {doc_id}")


def search_index(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    if not query:
        return []
    q_emb = _embed_texts([query])[0]
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_emb,
        limit=top_k,
        with_payload=True,
    )

    out = []
    for point in results.points:
        payload = point.payload or {}
        out.append({
            "doc_id": payload.get("doc_id"),
            "text": payload.get("text"),
            "score": float(point.score) if point.score is not None else None,
            "chunk_index": payload.get("chunk_index"),
        })
    return out
