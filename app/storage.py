"""Object storage abstraction: Amazon S3 in the cloud, a folder on disk locally."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from app.config import Settings, get_settings


class Storage(Protocol):
    def get(self, key: str) -> bytes | None: ...

    def put(self, key: str, data: bytes) -> None: ...

    def list(self, prefix: str) -> list[str]: ...

    def version(self, key: str) -> str | None: ...


class S3Storage:
    def __init__(self, bucket: str, region: str):
        import boto3

        if not bucket:
            raise ValueError("BUCKET_NAME must be set when STORAGE_BACKEND=s3")
        self.bucket = bucket
        self.s3 = boto3.client("s3", region_name=region)

    def get(self, key: str) -> bytes | None:
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return None

    def put(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def list(self, prefix: str) -> list[str]:
        keys: list[str] = []
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys += [obj["Key"] for obj in page.get("Contents", [])]
        return keys

    def version(self, key: str) -> str | None:
        """ETag changes whenever the object changes - used for cache invalidation."""
        try:
            return self.s3.head_object(Bucket=self.bucket, Key=key)["ETag"]
        except self.s3.exceptions.ClientError:
            return None


class LocalStorage:
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / key

    def get(self, key: str) -> bytes | None:
        p = self._path(key)
        return p.read_bytes() if p.exists() else None

    def put(self, key: str, data: bytes) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)  # atomic on the same filesystem

    def list(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())

    def version(self, key: str) -> str | None:
        p = self._path(key)
        return str(p.stat().st_mtime_ns) if p.exists() else None


def get_storage(settings: Settings | None = None) -> Storage:
    settings = settings or get_settings()
    if settings.storage_backend == "s3":
        return S3Storage(settings.bucket_name, settings.aws_region)
    return LocalStorage(settings.local_data_dir)
