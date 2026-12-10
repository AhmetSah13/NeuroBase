# NeuroBase

Local-first document intelligence. Upload PDF, DOCX, TXT or Markdown files and ask questions in
Turkish or English. Answers cite the passages they come from, or say that the documents do not
contain the answer. Everything runs on your computer, without paid APIs.

![A question answered with a citation](docs/images/ask.png)

| Documents | Evaluation |
| --- | --- |
| ![Uploaded documents with their processing status](docs/images/documents.png) | ![RAGAS results](docs/images/evaluation.png) |

All documents shown are synthetic. This is a portfolio project for local use: **it has no
authentication and must not be exposed to a network** (see [Security](#security)).

## Architecture

```mermaid
flowchart LR
    UI[Streamlit] -->|HTTP and SSE| API[FastAPI]
    API -->|document id| Redis[(Redis)]
    Redis --> Worker[Celery worker]
    API --> PG[(PostgreSQL + pgvector)]
    Worker --> PG
    API --> Ollama[Ollama, qwen3:4b]
    API -.optional.-> Extra[Elasticsearch, Qdrant, Langfuse]
```

1. **Upload.** The API checks type, content and size, stores the file in PostgreSQL and queues its
   id in Redis.
2. **Ingestion.** The Celery worker extracts the text (with OCR for scanned PDF pages), splits it
   into chunks of up to 1000 characters, embeds them on the CPU and deletes the stored file.
3. **Retrieval.** By default the question is compared with the chunks by cosine similarity.
4. **Answer.** The model writes structured output from numbered sources. Citations to sources that
   do not exist are removed; without a valid citation the answer becomes "insufficient evidence".

**Failure handling.** A document is `pending`, `processing`, `ready` or `failed`, and the status is
in PostgreSQL. Messages are acknowledged after the work, so a crashed worker does not lose a
document. Processing starts at most 3 times, unreadable files fail at once, and a restarted API
queues unfinished documents again. When Redis is down, an upload is refused and nothing is stored.

| Area | Technology |
| --- | --- |
| API | FastAPI, Pydantic, async SQLAlchemy, Alembic |
| Background work | Celery, Redis |
| Data | PostgreSQL 17, pgvector (HNSW), full-text search |
| Models | Ollama `qwen3:4b`; `intfloat/multilingual-e5-small` embeddings; a multilingual cross-encoder |
| Agent | LangChain, LangGraph, MCP |
| Documents | pypdf, python-docx, Tesseract |
| ML and LLMOps | scikit-learn, PyTorch, Transformers, PEFT (LoRA), MLflow, Langfuse, RAGAS |
| Interface | Streamlit, Plotly |
| Delivery | Docker, Docker Compose, GitHub Actions, uv, Ruff, Pytest, HTTPX |

## Feature status

| Feature | Status |
| --- | --- |
| Ingestion with Celery, OCR, vector search, cited answers, the Docker application | **Verified** with real runs |
| Hybrid search, reranking, category suggestions, report approval | **Verified** on small synthetic data |
| Agent mode: simple questions | **Experimental**: works, 14-30 s each |
| Agent mode: comparing documents | **Failing**: did not finish within 90 s in the last test |
| Elasticsearch, Qdrant, Langfuse | **Experimental**: each verified once with the API on the host, not from its container |
| Image understanding by a vision model | **Deferred**: 8 GB of GPU memory is needed for the language model |
| OpenAI and Gemini, MCP over stdio, CPU-only Ollama, macOS and Linux hosts | **Untested** |
| GitHub Actions | Linted and its steps run locally; **not yet run on GitHub** |

## Run

Needs Docker Desktop with Compose, an NVIDIA GPU (8 GB was used), 16 GB of memory and about 20 GB
of disk space: the images take 13 GB, of which Ollama is most.

```bash
docker compose up -d --build --wait                  # first build: several minutes
docker compose exec ollama ollama pull qwen3:4b      # once, 2.5 GB
```

Open http://127.0.0.1:8510. The API documentation is at http://127.0.0.1:8010/docs. Try the four
documents in `samples/` (PDF, DOCX, TXT and MD). Stop with `docker compose stop`; your data stays
in Docker volumes.

| Model | Size | Runs on | Downloaded |
| --- | --- | --- | --- |
| `qwen3:4b` | 2.5 GB | GPU | by the command above |
| `intfloat/multilingual-e5-small` | about 0.5 GB | CPU | at the first start |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | about 0.5 GB | CPU | when reranking is first used |

**Configuration.** Optional. Copy [config.example.env](config.example.env) to `.env`; any field in
`src/neurobase/config.py` can be set with a `NEUROBASE_` variable. Set `NEUROBASE_HF_CACHE` to
reuse models already in your Hugging Face cache.

**Ollama on the host.** Set `NEUROBASE_DOCKER_OLLAMA_URL=http://host.docker.internal:11434` and
name the services: `docker compose up -d --build --wait frontend worker`.

### Develop on the host

Needs [uv](https://docs.astral.sh/uv/). The worker stays in Docker, because Celery does not support
Windows.

```bash
docker compose up -d --build --wait postgres redis ollama worker   # also runs the migrations
uv sync
uv run uvicorn neurobase.api:app --host 127.0.0.1 --port 8010
uv run streamlit run frontend/app.py                               # in a second terminal
```

### Test

```bash
uv run ruff check .
uv run pytest                                 # integration tests are skipped without a database
docker compose exec postgres psql -U neurobase -c "CREATE DATABASE neurobase_test"
```

To include the integration tests, set `NEUROBASE_TEST_DATABASE_URL` to
`postgresql+asyncpg://neurobase:neurobase@127.0.0.1:55432/neurobase_test`. They empty that database.

CI runs Ruff, these tests with a real PostgreSQL, and both image builds. It never runs a language
model, downloads model weights or trains. `scripts/verify_e2e.py` and `scripts/verify_agent.py`
check a running application with real inference; remove the sample documents first.

## Results

Small synthetic sets, measured once on one computer. **They show that the pipelines work; they do
not show which method is better in general.** Details: [project status](docs/PROJECT_STATUS.md).

**Retrieval**: 24 short passages, 20 Turkish, English and cross-language questions. One question
is worth 0.05, so differences of one to three questions mean little.

| Strategy | Recall@1 | Recall@3 | Recall@5 | Median latency |
| --- | --- | --- | --- | --- |
| Vector (default) | 0.75 | 0.85 | 0.90 | 18 ms |
| Hybrid (vector + full text, RRF) | 0.65 | 0.85 | 0.90 | 24 ms |
| Hybrid with reranking | 0.90 | 0.95 | 0.95 | 154 ms |
| Elasticsearch (keyword only) | 0.45 | 0.65 | 0.70 | 36 ms |
| Qdrant (same vectors) | 0.75 | 0.85 | 0.90 | 24 ms |

**Classification**: 80 training and 32 test texts, 4 categories. The test topics are not in the
training set. One text is worth 0.03, and the texts are short and clean, so real documents will
score lower. The application uses TF-IDF because it needs no second Transformer in memory.

| Model | Accuracy | Macro F1 | Training (CPU) |
| --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.750 | 0.747 | 0.1 s |
| E5 encoder + LoRA | 0.938 | 0.937 | 23 s |

**Answers (RAGAS)**: 7 easy questions over 4 tiny documents. `qwen3:4b` **judged its own answers**,
so these are rough indications. Relevancy is misleading: the correct but terse answers "4 TL" and
"6" scored 0. Scores of the one unanswerable question do not apply; it was refused correctly.

| Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | --- | --- | --- |
| 1.00 | 0.53 | 1.00 | 1.00 |

### Reproduce

Model weights and experiment data are not in Git. These commands recreate them and `results/`:

```bash
uv sync --group ml
uv run python scripts/train_classifier.py     # models/ and data/; under a minute, unloads Ollama
docker compose restart api worker             # load the new classifier
uv run python scripts/evaluate_rag.py         # RAGAS; needs the running application
uv run python scripts/compare_retrieval.py    # prints results; needs an empty documents table
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db --host 127.0.0.1
```

Without a trained classifier everything works except category suggestions. The Evaluation page in
the container shows the `results/` that existed when its image was built.

## Optional services

Start one at a time; they are memory-hungry.

**Elasticsearch or Qdrant.** Their index is a copy: rebuild it after changing documents.

```bash
docker compose --profile qdrant up -d --wait qdrant        # or elasticsearch
uv run python scripts/build_index.py qdrant
docker compose --profile qdrant rm -fs qdrant              # stop and drop the index
```

**Langfuse tracing.** Traces contain questions, answers and document text. Run
`docker compose -f docker-compose.langfuse.yml up -d` (about 1.6 GB of memory), set the two
Langfuse keys from `config.example.env` in `.env`, run `docker compose up -d api` and open
http://localhost:3010 (`local@example.com`, `neurobase-local`). The credentials are placeholders.

**Hosted models.** Untested, and document text is sent to the provider. The Docker image does not
include the packages: run the API on the host after `uv sync --extra cloud`.

**OCR on a Windows host.** The worker image includes Tesseract; this is only needed by scripts
that read scanned files outside Docker. Install `UB-Mannheim.TesseractOCR` with winget and add
`tur.traineddata` to its `tessdata` folder.

## Agent mode

A LangGraph workflow in which every role uses the same local model, one call at a time. The
**supervisor** resolves references and judges complexity, **research** calls MCP tools,
**analysis** writes claims whose sources and numbers are checked, and for complex questions a
**critic** drops unsupported claims. Progress streams as server-sent events. A drafted report can
be exported only after a person approves it.

The API serves three read-only MCP tools at http://127.0.0.1:8010/mcp: `list_documents`,
`get_document_metadata` and `search_documents`.

With this small model, agent mode is slower and less reliable than basic mode.

## Security

- **There is no authentication.** Every port is published on 127.0.0.1 only. Any process on the
  computer can use the API, and a malicious web page could attempt a cross-site upload.
- The database password is a local default, and Redis has none.
- Document text is delimited and labelled as untrusted in prompts. This reduces the risk of prompt
  injection but does not remove it.
- In basic mode a citation proves that the source exists, not that it supports the claim.
- Containers run as a non-root user, except the official service images' own defaults.
- Known vulnerability: `diskcache` 5.6.3 (PYSEC-2026-2447, no fix released). Only the optional
  RAGAS evaluation uses it (`uv sync --group ml`); the application images do not contain it.

## License

The original code of this project is under the [MIT License](LICENSE). Dependencies, container
images and models keep their own licenses and are downloaded from their publishers, not
redistributed here:

| Model | License |
| --- | --- |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), by the Qwen team | Apache 2.0 |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), by Wang et al. | MIT |
| [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), by Sentence Transformers | Apache 2.0 |
