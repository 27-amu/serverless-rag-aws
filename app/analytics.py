"""Query analytics: every question is logged with latency and retrieval quality.

The summary answers the questions a team running a RAG system actually asks:
how fast is it, how often does retrieval fail, and which questions does the
knowledge base not cover yet (content gaps)?
"""
from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Protocol

import numpy as np

from app.config import Settings, get_settings


class AnalyticsSink(Protocol):
    def record(self, event: dict) -> None: ...

    def since(self, start: datetime) -> list[dict]: ...


def _now() -> datetime:
    return datetime.now(timezone.utc)


class DynamoSink:
    """Single-table design: pk='QUERY', sk='<iso timestamp>#<uuid>'. Old items expire via TTL."""

    def __init__(self, table_name: str, region: str, ttl_days: int):
        import boto3

        if not table_name:
            raise ValueError("ANALYTICS_TABLE must be set when ANALYTICS_BACKEND=dynamodb")
        self.table = boto3.resource("dynamodb", region_name=region).Table(table_name)
        self.ttl_days = ttl_days

    def record(self, event: dict) -> None:
        item = json.loads(json.dumps(event), parse_float=Decimal)  # DynamoDB needs Decimal
        item["pk"] = "QUERY"
        item["sk"] = f"{event['ts']}#{event['id']}"
        item["expires_at"] = int(time.time()) + self.ttl_days * 86400
        self.table.put_item(Item=item)

    def since(self, start: datetime) -> list[dict]:
        from boto3.dynamodb.conditions import Key

        items: list[dict] = []
        kwargs = {"KeyConditionExpression": Key("pk").eq("QUERY") & Key("sk").gte(start.isoformat())}
        while True:
            resp = self.table.query(**kwargs)
            items += resp["Items"]
            if "LastEvaluatedKey" not in resp:
                break
            kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
        return [json.loads(json.dumps(i, default=float)) for i in items]


class LocalSink:
    def __init__(self, data_dir: str):
        self.path = Path(data_dir) / "analytics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def since(self, start: datetime) -> list[dict]:
        if not self.path.exists():
            return []
        cutoff = start.isoformat()
        with self.path.open(encoding="utf-8") as f:
            events = [json.loads(line) for line in f if line.strip()]
        return [e for e in events if e["ts"] >= cutoff]


def get_sink(settings: Settings | None = None) -> AnalyticsSink:
    settings = settings or get_settings()
    if settings.analytics_backend == "dynamodb":
        return DynamoSink(settings.analytics_table, settings.aws_region, settings.analytics_ttl_days)
    return LocalSink(settings.local_data_dir)


def build_event(question: str, **fields) -> dict:
    return {"id": uuid.uuid4().hex, "ts": _now().isoformat(), "question": question, **fields}


def summarize(events: list[dict], min_score: float) -> dict:
    """Aggregate raw query events into dashboard-ready metrics."""
    if not events:
        return {"total_queries": 0}
    latency = np.array([e["latency_ms"] for e in events], dtype=float)
    top_scores = np.array([e.get("top_score", 0.0) for e in events], dtype=float)
    unanswered = [e for e in events if not e.get("answered", True)]

    normalised = Counter(e["question"].strip().lower().rstrip("?") for e in events)
    gaps = Counter(e["question"].strip().lower().rstrip("?") for e in unanswered)
    sources = Counter(s for e in events for s in e.get("sources", []))

    return {
        "total_queries": len(events),
        "latency_ms": {
            "p50": round(float(np.percentile(latency, 50)), 1),
            "p95": round(float(np.percentile(latency, 95)), 1),
            "max": round(float(latency.max()), 1),
        },
        "retrieval": {
            "avg_top_score": round(float(top_scores.mean()), 3),
            "low_confidence_rate": round(float((top_scores < min_score).mean()), 3),
            "unanswered_rate": round(len(unanswered) / len(events), 3),
        },
        "top_questions": normalised.most_common(5),
        "content_gaps": gaps.most_common(5),
        "most_cited_documents": sources.most_common(5),
    }


def window_start(hours: int) -> datetime:
    return _now() - timedelta(hours=hours)
