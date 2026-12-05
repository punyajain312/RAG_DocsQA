"""Qdrant collection management: upsert chunks, vector search."""

import logging
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

logger = logging.getLogger(__name__)

_CLIENT: QdrantClient | None = None

# Goes up whenever indexed content changes, so caches of search results and
# answers can tell theirs are stale.
_GENERATION = 0


def generation() -> int:
    return _GENERATION


def _changed() -> None:
    global _GENERATION
    _GENERATION += 1


def get_client(
    host: str, port: int, url: str = "", api_key: str = "", path: str = ""
) -> QdrantClient:
    global _CLIENT
    if _CLIENT is None:
        if path == ":memory:":
            _CLIENT = QdrantClient(":memory:")
            logger.info("Using embedded in-memory Qdrant")
        elif path:
            _CLIENT = QdrantClient(path=path)
            logger.info("Using embedded Qdrant stored in %s", path)
        elif url:
            _CLIENT = QdrantClient(url=url, api_key=api_key or None)
            logger.info("Connected to Qdrant Cloud at %s", url)
        else:
            _CLIENT = QdrantClient(host=host, port=port)
            logger.info("Connected to Qdrant at %s:%d", host, port)
    return _CLIENT


def client_from_settings() -> QdrantClient:
    """The one Qdrant client of this process, built from the settings."""
    from app.config import settings

    return get_client(
        settings.qdrant_host,
        settings.qdrant_port,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        path=settings.qdrant_path,
    )


def count_points(client: QdrantClient, collection_name: str) -> int:
    return client.count(collection_name=collection_name, exact=True).count


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create the collection if it does not exist.

    If Qdrant cannot be reached this raises, instead of trying to create a
    collection on a server that is not there.
    """
    if client.collection_exists(collection_name):
        logger.debug("Collection '%s' already exists", collection_name)
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=qdrant_models.VectorParams(
            size=vector_size,
            distance=qdrant_models.Distance.COSINE,
        ),
    )
    logger.info("Created collection '%s' (dim=%d)", collection_name, vector_size)


# Fixed namespace for turning chunk ids into Qdrant point ids.
_POINT_NAMESPACE = uuid.UUID("6f1d2c1e-8a47-4b3a-9c56-2d4f7e9b1a30")


def point_id(source_filename: str, chunk_id: str) -> str:
    """The Qdrant point id for one chunk.

    It is derived from the chunk, not random, so indexing the same chunk again
    overwrites the existing point instead of adding a second copy of it.
    """
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{source_filename}:{chunk_id}"))


def delete_document(client: QdrantClient, collection_name: str, source_filename: str) -> None:
    """Remove every chunk of one file."""
    _changed()
    client.delete(
        collection_name=collection_name,
        points_selector=qdrant_models.FilterSelector(
            filter=qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="source_filename",
                        match=qdrant_models.MatchValue(value=source_filename),
                    )
                ]
            )
        ),
    )


def upsert_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: list[dict],
    vectors: list[list[float]],
    document_id: str = "",
) -> int:
    """Index the chunks of one file, replacing whatever that file had before.

    Uploading a file again, edited or not, must not leave stale or duplicate
    chunks behind: duplicates would be retrieved together and crowd other
    sources out of the answer. So the file's old chunks are removed first.
    Returns the number of points written.
    """
    if not chunks:
        return 0

    for filename in {c["source_filename"] for c in chunks}:
        delete_document(client, collection_name, filename)

    points = [
        qdrant_models.PointStruct(
            id=point_id(chunk["source_filename"], chunk["chunk_id"]),
            vector=vector,
            payload={
                "chunk_id": chunk["chunk_id"],
                "document_id": document_id,
                "source_filename": chunk["source_filename"],
                "page_number": chunk["page_number"],
                "text": chunk["text"],
                "token_count": chunk.get("token_count", 0),
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    client.upsert(collection_name=collection_name, points=points)
    _changed()
    logger.info("Upserted %d points into '%s'", len(points), collection_name)
    return len(points)


def search(
    client: QdrantClient,
    collection_name: str,
    query_vector: list[float],
    top_k: int = 20,
) -> list[dict]:
    """Return top-k results as list of payload dicts with score."""
    # qdrant-client >= 1.7 replaced .search() with .query_points()
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    hits = []
    for r in response.points:
        payload = dict(r.payload)
        payload["score"] = r.score
        hits.append(payload)

    logger.debug("Vector search returned %d hits (top_k=%d)", len(hits), top_k)
    return hits


def list_documents(client: QdrantClient, collection_name: str) -> list[dict]:
    """Every indexed file with its chunk count, sorted by name."""
    counts: dict[str, int] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=["source_filename"],
            with_vectors=False,
        )
        for point in points:
            name = (point.payload or {}).get("source_filename", "")
            counts[name] = counts.get(name, 0) + 1
        if offset is None:
            break
    return [{"filename": name, "chunks": n} for name, n in sorted(counts.items())]


def is_healthy(client: QdrantClient) -> bool:
    try:
        client.get_collections()
        return True
    except Exception:
        return False
