"""Text extraction and chunking."""
from __future__ import annotations

import io
import re


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith((".txt", ".md", ".markdown", ".csv", ".json")):
        return data.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {filename}")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and sentence boundaries.

    chunk_size and overlap are measured in characters.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            # Prefer to cut at a paragraph break, then a sentence end, in the last 40% of the window
            min_cut = int(chunk_size * 0.6)
            cut = window.rfind("\n\n", min_cut)
            if cut == -1:
                cut = max(window.rfind(". ", min_cut), window.rfind("? ", min_cut), window.rfind("! ", min_cut))
                if cut != -1:
                    cut += 1  # keep the punctuation
            if cut != -1:
                end = start + cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks
