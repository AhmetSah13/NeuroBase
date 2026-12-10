# Master Plan

| Phase | Scope | Status |
| --- | --- | --- |
| 1. Core RAG | uv, FastAPI, Pydantic, async SQLAlchemy, Alembic, pgvector, PDF/DOCX/TXT/Markdown ingestion, local embeddings, Ollama, cited answers, Streamlit | Done |
| 2. Agentic AI | LangChain, LangGraph, small multi-agent workflow, tool calling, structured outputs, memory, SSE streaming, MCP server and client, human approval, guardrails, optional OpenAI and Gemini | Accepted with limitations |
| 3. Advanced retrieval | Transformers, PyTorch, hybrid and full-text search, HNSW, reranking, Elasticsearch and Qdrant comparisons, Tesseract OCR, minimal multimodal analysis | Done; multimodal deferred |
| 4. ML and LLMOps | NumPy, Pandas, scikit-learn classification, small fine-tuning and LoRA experiment, MLflow, Langfuse, RAGAS, bilingual evaluation set, quality/latency/token comparisons, Plotly | Done |
| 5. Infrastructure and release | Redis, Celery, wider tests, application Docker images, GitHub Actions, final README and results, public repository after approval | Done |

Principles: small working integrations, local inference first, no paid APIs, real measurements.
