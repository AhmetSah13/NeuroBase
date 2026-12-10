# Project Status

**All five phases are implemented** (2026-12-10). Phase 2 is accepted with its limitations:
document comparison in agent mode still fails.

## Phase 5 results

Verified on Windows 11 with Docker Desktop, with real runs:

- **Application:** `docker compose up -d --wait` started all seven services healthy in 23 s from
  built images and cached models. Images: backend 2.63 GB (API, worker and migrations share it),
  frontend 0.89 GB.
- **Celery:** the four samples and a scanned two-page PDF (OCR in the container) became ready. A
  corrupt PDF failed with a clear message. A worker killed during a 20-page scan, followed by an
  API restart, lost nothing: the document was finished once, with no duplicate chunks.
- **Redis stopped:** an upload was refused with 503 after 20 s and nothing was stored. The worker
  reconnected by itself.
- **RAG in a browser:** a Turkish question got the right answer, with a citation to page 1, in 6.3 s.
- **Evaluation page and MLflow interface:** both displayed their recorded results.
- **Tests:** 55 pass, of which 5 are integration tests with PostgreSQL. Ruff and actionlint pass.
  The workflow itself has not run on GitHub.

**Dependencies.** `pip-audit` on every locked package found one known vulnerability, in `diskcache`
5.6.3 (PYSEC-2026-2447, no fix released). Only RAGAS uses it, so it is not in the images. The
lowered `cryptography` 50.0.2 and `jiter` 0.18.0 have none. `jiter` is not in the images;
`cryptography` is, through MCP. Adding Celery lowered `python-dateutil` 4.0.0 to 2.9.0.post0 and
`packaging` 26.4 to 26.3.

## Phase 4 results

**Document classification.** 112 hand-written synthetic texts, four categories, half Turkish and
half English: 80 for training and 32 for testing. The 16 test topics never appear in training, in
either language. Settings were fixed beforehand; one run each, on the CPU.

| Model | Accuracy | Precision | Recall | Macro F1 | Training |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.750 | 0.792 | 0.750 | 0.747 | 0.1 s |
| E5 encoder + LoRA (149 thousand of 117.8 million parameters, 120 steps) | 0.938 | 0.941 | 0.938 | 0.937 | 23 s |

Rows are actual and columns predicted: technical, finance, legal, hr.

| | TF-IDF | LoRA |
| --- | --- | --- |
| technical | 5 2 1 0 | 8 0 0 0 |
| finance | 0 6 2 0 | 0 7 0 1 |
| legal | 0 0 8 0 | 0 0 8 0 |
| hr | 1 1 1 5 | 0 0 1 7 |

One text is worth 0.03, and the texts are short and clean, so real documents will score lower.

**Answers (RAGAS).** Seven questions, with `qwen3:4b` answering and judging, 38 judge calls in
59 s. Four scores of the unanswerable question do not apply; it was refused correctly.

| Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | --- | --- | --- |
| 1.00 | 0.53 | 1.00 | 1.00 |

- **Answer relevancy is misleading here.** Four questions scored 0.77-0.82. The correct but terse
  answers "4 TL" and "6" scored 0, which pulls the mean down.
- The perfect scores come from easy questions over four tiny documents. As a check, the judge gave
  0 to one wrong answer and to irrelevant context, for precision and for recall.
- Generation took 4.0-11.3 s a question, with 286-806 output tokens at about 75 tokens/s.
- An earlier attempt was stopped. The judge reasoned until its output limit on nearly every call,
  so it now runs without thinking. In that attempt one question also failed at the answer's output
  limit, and succeeded in the final run.

**Langfuse.** One real agent question produced one trace: the LangGraph nodes, two MCP tool calls,
four model calls with token counts, and latency (26.1 s in total). `/ask` calls were traced too.
The stack used about 1.6 GB of memory and is now stopped. Basic-mode chat tracing was not run.

**MLflow.** Both classification models are recorded with metrics and artifacts in `data/mlflow.db`.
The MLflow web interface was not started.

**OCR on Windows.** Native Tesseract read a two-page scan through the API in 1 s, with page numbers.
With Turkish and English data loaded, the English word "Invoices" was read as "İnvoices".

## Phase 3 results

`scripts/compare_retrieval.py` on a synthetic set: 24 short passages, 20 Turkish, English and
cross-language questions, default settings. Latency is measured in process, without HTTP.

| Strategy | Recall@1 | Recall@3 | Recall@5 | Median latency |
| --- | --- | --- | --- | --- |
| Vector (pgvector) | 0.75 | 0.85 | 0.90 | 18 ms |
| Hybrid (RRF) | 0.65 | 0.85 | 0.90 | 24 ms |
| Hybrid with reranking | 0.90 | 0.95 | 0.95 | 154 ms |
| Elasticsearch (keyword only) | 0.45 | 0.65 | 0.70 | 36 ms |
| Qdrant (same vectors) | 0.75 | 0.85 | 0.90 | 24 ms |

**This does not show which strategy is better in general.** One question is worth 0.05 and several
differences are one to three questions. Observations about this set only:

- Hybrid ranked first less often than vector search: matching any question word lets passages that
  share only a common word into the fusion. Reranking corrected this.
- Keyword search cannot answer questions written in another language than the passage.
- Qdrant gave the same results as pgvector, as expected from the same vectors.
- Reranking ten 1000-character passages took about 0.5 s; the set above has short ones.

Also verified with real runs:

- **Indexes:** on 5000 temporary rows PostgreSQL used the HNSW and full-text indexes. With few
  rows it may correctly choose a sequential scan. The migration ran up, down and up.
- **OCR:** a two-page synthetic Turkish scan was read in 3 s. A Turkish question was answered with a
  citation to page 2, through the API and the UI. "Ödemeler" was read as "Odemeler". That run
  used a temporary container; native Tesseract was verified in Phase 4.
- **Elasticsearch and Qdrant:** run one at a time (about 940 MB and 100 MB of memory), then
  removed. A stopped service or missing index gives a clear message.
- **Streamlit:** the strategy selector and a reranked answer, with Streamlit's test client.
- 41 unit tests and Ruff pass.

**Multimodal inference is deferred.** A vision model would compete with `qwen3:4b` for 8 GB of GPU
memory. OCR only extracts text; it does not interpret images.

## Agent mode verification (final code)

Real `qwen3:4b` inference, 4096-token context, the four files in `samples/`, one run per question:

| Scenario | Result |
| --- | --- |
| Simple question (battery life) | Pass, 30 s: model called `list_documents` and `search_documents` over MCP, correct cited answer |
| Insufficient evidence (price) | Pass, 14 s: the right document was searched, then refused |
| Comparison of two documents | **Fail**, stopped at the 90 s test limit: both documents were searched and both drafted claims were correct, but the critic rejected them and the revision did not finish |

A run just before failed the simple question and the comparison. It exposed two bugs, now fixed:
tool output was cut so the model could not see every filename, and file metadata was mixed into the
analyst's sources. In that run the critic also accepted four irrelevant claims.

What the stabilization changed: simple questions skip the critic and stop searching at the first
passages; no evidence ends the run; a revision happens only when no claim survives; schemas are
smaller; each model call is limited to 75 s and a request to 180 s; invalid output falls back or
gives a clear message instead of an error.

Before the stabilization, the following were checked, and not repeated since:

- Browser: SSE progress and answer, report creation, approval and download, in basic mode.
- Export API: 403 while pending and after rejection; a second decision gets 409.
- Agent follow-up question and an injected document, in real inference.

Not verified: OpenAI and Gemini (never called), the MCP stdio transport, agent mode in a browser,
and basic follow-up rewriting since its fix (before it, the question was left unchanged).

## Phase 1 results

Ingestion of 4 formats, top-1 retrieval 7/7, cited answers 7/7, insufficient evidence 4/4.
Generation median 4.5 s, max 15.7 s, about 75 tokens/s; retrieval median 23-26 ms.
The sample set is tiny: these are smoke tests, not a quality benchmark.

## Decisions

- **Thinking stays on for answers.** Without it this model wrongly reports insufficient evidence.
  This was confirmed again for the analyst. Planning and rewriting run without it.
- **All agent tools go through MCP**, so the external and internal tools are the same code.
- **Conditional routing.** The model decides whether a question is simple or complex, the tools,
  and what to do if the critic accepts nothing. Code decides everything else.
- **Report approval is a database status**, not a LangGraph interrupt. It survives restarts and
  needs no checkpointer.
- **Minimum similarity is 0.75**; E5 scores are compressed.
- **Vector search stays the default.** The comparison is too small to justify changing it. Agent
  mode and MCP always use vector search.
- **PostgreSQL holds all content.** Other searches only return chunk ids, so deleted documents
  never appear in results.
- **Text is indexed in Turkish and English**, without language detection.
- **Reranker:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, for its size and Apache 2.0
  licence. Its ranking training did not include Turkish; only its base model is multilingual.
- **Elasticsearch and Qdrant use plain HTTP**: a few requests do not justify two client libraries.
- **Training runs on the CPU.** The installed PyTorch is CPU-only and LoRA took 23 s, so a 3 GB CUDA
  build was not worth it. The GPU stays with Ollama.
- **TF-IDF, not LoRA, suggests categories**, although LoRA scored higher. It needs no second
  Transformer in memory and no extra packages while serving.
- **Langfuse has its own Compose file**, because it needs six containers. Tracing is off without keys.
- **Uploaded files wait in PostgreSQL, and Redis carries only their ids.** Status, file and queue
  message cannot disagree for long, the API and worker need no shared folder, and no document text
  enters Redis. Files are deleted after processing.
- **One backend image** for the API, worker and migrations, instead of three near-identical ones.
- **The example configuration is `config.example.env`**: local rules keep `.env.*` files untouched.

## Known limits

- Agent mode took 14-30 s for simple questions and over 80 s for comparisons.
- The 4096-token context holds the prompt, reasoning and answer, so agent mode uses at most
  4000 characters of sources.
- **The critic is unreliable.** It uses the same small model as the analyst and has rejected correct
  claims. Simple questions get only the source and number checks. It does not check relevance. The number check rejects
  figures that are not written as digits in the source, including correct calculations.
- Injection detection is a short English and Turkish pattern list. It runs in agent mode only.
- **The category suggestion knows only four categories** and has no "other". The library rules were
  labelled `hr`. Below 0.4 confidence nothing is suggested: on the test set that leaves 12 of 32
  suggestions, 11 of them correct.
- RAGAS uses the same small model as answering, so its scores are rough indications.
- MLflow and RAGAS lowered two locked versions: `cryptography` 51.0.1 to 50.0.2, `jiter` 0.19.0 to
  0.18.0.
- A document that exceeds the 20-minute processing limit fails, but a stuck parser thread may stay
  in the worker until it restarts. One document is processed at a time.
- Refusing an upload while Redis is down takes about 20 s.
- No authentication. Text files must be UTF-8.
- OCR covers pages without any text. A scanned page with some digital text, such as a stamp, is not
  recognised. If Tesseract is missing, scanned pages of a mixed PDF are skipped with only a log
  warning.
- Full-text ranking does not weigh rare words more than common ones, and the minimum similarity
  does not apply to keyword matches.
- The Elasticsearch and Qdrant indexes are rebuilt by hand and become outdated after uploads.
