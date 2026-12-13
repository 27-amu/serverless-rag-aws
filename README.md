# Serverless RAG on AWS

**🚀 Live demo: [amit-serverless-rag.streamlit.app](https://amit-serverless-rag.streamlit.app)** 
Free hosted demo of the same pipeline (local storage, local embeddings, Groq LLM). The AWS version deploys with `./deploy.sh`.

<details><summary>Run the demo yourself</summary>

Deploy `demo/streamlit_app.py` on [Streamlit Community Cloud](https://share.streamlit.io) (Python 3.12) and add a free [Groq API key](https://console.groq.com/keys) to the app's secrets:

```toml
GROQ_API_KEY = "gsk_..."
```
Locally: `GROQ_API_KEY=gsk_... streamlit run demo/streamlit_app.py`. Without a key the demo runs in an offline mode.
</details>

A document question-answering service built on **AWS Lambda, API Gateway, S3, DynamoDB and Amazon Bedrock**, deployed with **Terraform**.
Upload a PDF or Markdown file to S3 and it is indexed automatically. Ask a question over HTTP and get an answer grounded in your documents, with citations.
Every query is logged, and an analytics API reports latency, retrieval quality, and the questions your documents can't answer yet.

```
            upload                     S3 event
 user ──► S3 bucket (docs/) ──────────────────────► Ingest Lambda ──► Bedrock Titan embeddings
                 ▲                                       │
                 │  index/vectors.npy + meta.json  ◄─────┘
                 │
 user ──► API Gateway (HTTP) ──► API Lambda (FastAPI + Mangum)
                                   │  1. embed question (Bedrock)
                                   │  2. cosine search over in-memory index (NumPy)
                                   │  3. answer with citations (Bedrock Converse API)
                                   └─ 4. log metrics ──► DynamoDB (TTL 30 days) ──► /analytics/*
```

## Features

- **Event-driven ingestion.** S3 `ObjectCreated` and `ObjectRemoved` events trigger a Lambda that extracts the text, chunks it, embeds it and updates the index. Re-uploading a file replaces its old chunks.
- **Serverless vector search.** The index is a NumPy matrix stored in S3. Warm Lambdas cache it in memory and reload only when the object's ETag changes. Idle cost is close to zero because there's no always-on vector database.
- **Grounded answers.** Chunks below a similarity threshold are dropped. If nothing relevant is left, the API returns "not found" **without calling the LLM**, which saves tokens and avoids hallucinated answers.
- **AI analytics.** Each question is logged to DynamoDB with its retrieval and generation latency, top similarity score, cited documents and whether it was answered.
  - `GET /analytics/summary` returns p50/p95 latency, low-confidence rate, top questions, most-cited documents and content gaps.
  - `GET /analytics/unanswered` lists questions the documents don't cover.
- **Infrastructure as code.** Terraform creates S3 (private, encrypted), DynamoDB (on-demand, TTL), ECR, two Lambdas from one container image, an HTTP API with throttling, least-privilege IAM, CloudWatch log retention and an error alarm.
- **Runs locally for free.** Set `LLM_PROVIDER=ollama` with `STORAGE_BACKEND=local` and no AWS account is needed.
- **Tested.** Unit tests cover the core logic, with an end-to-end API test. The Lambda and DynamoDB tests run against mocked AWS ([moto](https://github.com/getmoto/moto)). GitHub Actions runs lint, the tests and `terraform validate`.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status and number of indexed chunks |
| POST | `/ask` | `{"question": "...", "top_k": 4}` returns the answer, sources and latency |
| GET | `/documents` | Indexed documents with chunk counts |
| GET | `/analytics/summary?hours=24` | Latency percentiles, retrieval quality, top questions, content gaps |
| GET | `/analytics/unanswered?hours=168` | Recent questions the knowledge base couldn't answer |

## Run locally (no AWS)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# Free local models: https://ollama.com
ollama pull llama3.2 && ollama pull nomic-embed-text
export LLM_PROVIDER=ollama STORAGE_BACKEND=local ANALYTICS_BACKEND=local MIN_SCORE=0.45

python scripts/upload.py sample_docs/*.md        # builds ./data/index
uvicorn app.api:app --reload                     # http://localhost:8000/docs

curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"How many days of annual leave can I carry over?"}'
curl -s localhost:8000/analytics/summary
```

Different embedding models produce different similarity ranges. Tune `MIN_SCORE` by checking `top_score` in `/analytics/summary`. Rebuild the index (`python scripts/upload.py ...`) whenever you change the embedding model.

## Deploy to AWS

Prerequisites: AWS CLI v2 configured, Docker, Terraform ≥ 1.5, and Bedrock model access enabled for **Titan Text Embeddings V2** and your chat model (default `amazon.nova-micro-v1:0`) in the Bedrock console.

```bash
./deploy.sh                                           # builds, pushes and applies Terraform
BUCKET=$(terraform -chdir=infra output -raw bucket_name)
API=$(terraform -chdir=infra output -raw api_url)

python scripts/upload.py --bucket "$BUCKET" sample_docs/*.md
sleep 15
curl -s "$API/ask" -H 'content-type: application/json' -d '{"question":"Who approves production AWS access?"}'
curl -s "$API/analytics/summary"
```

- If your account's Lambda concurrency limit is 10 (common on new accounts), apply with `-var ingest_reserved_concurrency=-1`.
- To use a cross-region inference profile instead, set `bedrock_chat_model` to e.g. `us.amazon.nova-micro-v1:0`.

Tear down with `terraform -chdir=infra destroy`.

**Cost:** All resources are pay-per-use. With light demo traffic the cost is mainly Bedrock tokens, usually cents.

## Tests

```bash
pytest -q          # unit + API + mocked-AWS tests, no network needed
```

## Project layout

```
app/
  api.py            FastAPI routes + Mangum Lambda handler
  ingest.py         S3-event ingestion Lambda (extract -> chunk -> embed -> upsert)
  rag.py            retrieval, threshold filtering, prompting, analytics logging
  vector_index.py   NumPy cosine index persisted to S3, ETag-based cache
  analytics.py      DynamoDB / JSONL sinks and metric aggregation
  llm.py            Bedrock, Ollama and fake providers
  storage.py        S3 / local filesystem abstraction
  chunking.py       PDF/Markdown extraction and overlap chunking
infra/              Terraform (S3, DynamoDB, ECR, Lambda, API Gateway, IAM, CloudWatch)
tests/              pytest suite (moto for AWS)
```

## Design notes

- **Why NumPy and not OpenSearch or pgvector?** An exact cosine search over 50k chunks of 512 dimensions takes a few milliseconds and needs about 100 MB of memory. A managed vector database has a monthly minimum cost. Past a few hundred thousand chunks, swap `VectorIndex` for OpenSearch Serverless or pgvector. The rest of the code doesn't change.
- **Concurrent uploads.** The ingest Lambda uses reserved concurrency 1, so index writes are serialised and can't overwrite each other.
