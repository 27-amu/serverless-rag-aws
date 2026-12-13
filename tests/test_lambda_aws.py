"""Tests the S3-triggered ingest Lambda and the DynamoDB analytics sink against mocked AWS (moto)."""
import boto3
import pytest
from moto import mock_aws

BUCKET = "test-rag-bucket"
TABLE = "test-rag-analytics"


@pytest.fixture()
def aws(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    monkeypatch.setenv("BUCKET_NAME", BUCKET)
    monkeypatch.setenv("ANALYTICS_BACKEND", "dynamodb")
    monkeypatch.setenv("ANALYTICS_TABLE", TABLE)
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        boto3.client("dynamodb", region_name="us-east-1").create_table(
            TableName=TABLE,
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}, {"AttributeName": "sk", "KeyType": "RANGE"}],
            AttributeDefinitions=[
                {"AttributeName": "pk", "AttributeType": "S"},
                {"AttributeName": "sk", "AttributeType": "S"},
            ],
        )
        yield s3


def s3_event(key, name="ObjectCreated:Put"):
    return {"Records": [{"eventName": name, "s3": {"bucket": {"name": BUCKET}, "object": {"key": key}}}]}


def test_ingest_lambda_create_and_delete(aws):
    from app.ingest import handler

    aws.put_object(Bucket=BUCKET, Key="docs/policy.md", Body=b"# Policy\nEmployees get 24 days of annual leave.")
    out = handler(s3_event("docs/policy.md"), None)
    assert out["changed"] == {"policy.md": 1}
    keys = {o["Key"] for o in aws.list_objects_v2(Bucket=BUCKET)["Contents"]}
    assert {"index/vectors.npy", "index/meta.json"} <= keys

    out = handler(s3_event("docs/policy.md", "ObjectRemoved:Delete"), None)
    assert out["total_chunks"] == 0


def test_dynamodb_analytics_roundtrip(aws):
    from app.analytics import build_event, get_sink, window_start

    sink = get_sink()
    sink.record(build_event("what is the leave policy?", latency_ms=123.4, top_score=0.61, answered=True))
    events = sink.since(window_start(1))
    assert len(events) == 1 and events[0]["latency_ms"] == 123.4
