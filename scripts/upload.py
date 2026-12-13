"""Upload documents.

Cloud:  python scripts/upload.py --bucket <bucket> file1.pdf file2.md
        (S3 triggers the ingest Lambda automatically)
Local:  python scripts/upload.py file1.pdf file2.md
        (copies into ./data/docs and rebuilds the local index)
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.ingest import ingest_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--bucket", help="S3 bucket name (omit for local mode)")
    args = parser.parse_args()
    settings = get_settings()

    if args.bucket:
        import boto3

        s3 = boto3.client("s3", region_name=settings.aws_region)
        for f in args.files:
            key = settings.docs_prefix + f.name
            s3.upload_file(str(f), args.bucket, key)
            print(f"uploaded s3://{args.bucket}/{key}")
        print("The ingest Lambda indexes new files within a few seconds.")
        return

    docs_dir = Path(settings.local_data_dir) / settings.docs_prefix
    docs_dir.mkdir(parents=True, exist_ok=True)
    for f in args.files:
        shutil.copy(f, docs_dir / f.name)
    counts = ingest_all(settings)
    for doc, n in counts.items():
        print(f"indexed {doc}: {n} chunks")


if __name__ == "__main__":
    main()
