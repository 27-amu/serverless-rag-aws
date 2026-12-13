"""Embedding and text-generation providers.

- BedrockProvider: Amazon Titan embeddings + any Bedrock chat model via the Converse API.
- OllamaProvider:  local models (free) for development.
- FakeProvider:    deterministic hashing embeddings, used by the unit tests.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Protocol

import numpy as np

from app.config import Settings, get_settings


class Provider(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...

    def generate(self, system: str, prompt: str) -> str: ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class BedrockProvider:
    def __init__(self, settings: Settings):
        import boto3

        self.s = settings
        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:  # Titan v2 embeds one input per request
            body = json.dumps(
                {"inputText": text[:8000], "dimensions": self.s.embed_dimensions, "normalize": True}
            )
            resp = self.client.invoke_model(modelId=self.s.bedrock_embed_model, body=body)
            vectors.append(json.loads(resp["body"].read())["embedding"])
        return _normalize(np.array(vectors))

    def generate(self, system: str, prompt: str) -> str:
        resp = self.client.converse(
            modelId=self.s.bedrock_chat_model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 600, "temperature": 0.1},
        )
        return resp["output"]["message"]["content"][0]["text"].strip()


class OllamaProvider:
    def __init__(self, settings: Settings):
        import requests

        self.s = settings
        self.http = requests.Session()

    def embed(self, texts: list[str]) -> np.ndarray:
        r = self.http.post(
            f"{self.s.ollama_url}/api/embed",
            json={"model": self.s.ollama_embed_model, "input": texts},
            timeout=120,
        )
        r.raise_for_status()
        return _normalize(np.array(r.json()["embeddings"]))

    def generate(self, system: str, prompt: str) -> str:
        r = self.http.post(
            f"{self.s.ollama_url}/api/chat",
            json={
                "model": self.s.ollama_chat_model,
                "stream": False,
                "options": {"temperature": 0.1},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class FakeProvider:
    """Bag-of-words hashing embeddings. No network, fully deterministic."""

    dims = 256

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[i, h % self.dims] += 1.0
        return _normalize(out)

    def generate(self, system: str, prompt: str) -> str:
        context = prompt.split("Context:", 1)[-1].strip()
        return "Based on the documents [1]: " + context[:200]


class GroqProvider:
    """Free hosted demo: Groq for answers, local fastembed model for embeddings."""

    def __init__(self, settings: Settings):
        from app.free_providers import LocalEmbedder

        self.s = settings
        self.embedder = LocalEmbedder()

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.embed(texts)

    def generate(self, system: str, prompt: str) -> str:
        from app.free_providers import groq_chat

        return groq_chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                         self.s.groq_api_key, self.s.groq_model)


def get_provider(settings: Settings | None = None) -> Provider:
    settings = settings or get_settings()
    name = settings.llm_provider.lower()
    if name == "bedrock":
        return BedrockProvider(settings)
    if name == "ollama":
        return OllamaProvider(settings)
    if name == "groq":
        return GroqProvider(settings)
    if name == "fake":
        return FakeProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
