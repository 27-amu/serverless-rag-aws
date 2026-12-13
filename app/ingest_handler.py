"""Lambda entry point for the ingestion function (kept separate so the image CMD is explicit)."""
from app.ingest import handler  # noqa: F401
