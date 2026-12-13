"""Document ingestion: extract -> chunk -> embed -> upsert into the vector index.

Runs as an S3-triggered Lambda in the cloud (see handler) or directly on a laptop.
"""
from __future__ import annotations

import logging
import urllib.parse

import numpy as np

from app.chunking import chunk_text, extract_text
from app.config import Settings, get_settings
from app.llm import Provider, get_provider
from app.storage import Storage, get_storage
from app.vector_index import VectorIndex

log = logging.getLogger()
log.setLevel(logging.INFO)

EMBED_BATCH = 32


def doc_id_for(key: str, settings: Settings) -> str:
    return key.removeprefix(settings.docs_prefix)


def ingest_document(
    key: str, storage: Storage, provider: Provider, index: VectorIndex, settings: Settings
) -> int:
    data = storage.get(key)
    if data is None:
        raise FileNotFoundError(key)
    text = extract_text(key, data)
    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    doc_id = doc_id_for(key, settings)
    if not chunks:
        index.remove_document(doc_id)
        return 0
    vectors = [provider.embed(chunks[i:i + EMBED_BATCH]) for i in range(0, len(chunks), EMBED_BATCH)]
    index.upsert_document(doc_id, chunks, np.vstack(vectors))
    return len(chunks)


def ingest_all(settings: Settings | None = None, provider: Provider | None = None) -> dict[str, int]:
    """Re-index every document under the docs prefix (useful for local runs and rebuilds)."""
    settings = settings or get_settings()
    storage, provider = get_storage(settings), provider or get_provider(settings)
    index = VectorIndex()
    counts = {}
    for key in storage.list(settings.docs_prefix):
        try:
            counts[doc_id_for(key, settings)] = ingest_document(key, storage, provider, index, settings)
        except ValueError as exc:  # unsupported file type
            log.warning("Skipping %s: %s", key, exc)
    index.save(storage, settings.index_prefix)
    return counts


def handler(event, context):
    """AWS Lambda entry point for S3 ObjectCreated / ObjectRemoved notifications.

    Reserved concurrency of 1 (set in Terraform) serialises index writes, so two uploads
    can never overwrite each other's changes.
    """
    settings = get_settings()
    storage, provider = get_storage(settings), get_provider(settings)
    index = VectorIndex.load(storage, settings.index_prefix)
    changed = {}
    for record in event.get("Records", []):
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])
        if not key.startswith(settings.docs_prefix):
            continue
        doc_id = doc_id_for(key, settings)
        if record["eventName"].startswith("ObjectRemoved"):
            changed[doc_id] = -index.remove_document(doc_id)
            continue
        try:
            changed[doc_id] = ingest_document(key, storage, provider, index, settings)
        except ValueError as exc:
            log.warning("Skipping %s: %s", key, exc)
    if changed:
        index.save(storage, settings.index_prefix)
    log.info("Ingest result: %s (index now %d chunks)", changed, len(index))
    return {"changed": changed, "total_chunks": len(index)}
