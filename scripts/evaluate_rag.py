"""Evaluate basic-mode answers with RAGAS, using the local model as the judge.

Needs `uv sync --group ml` and the running API. The sample files must not be uploaded already;
this script removes its own copies. Every model call and the whole run have a time limit, and
every metric that fails or cannot apply is recorded with the reason instead of a score.
"""

import asyncio
import json
import math
import os
import statistics
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import httpx
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from neurobase.chat_models import build_chat_model, generate_structured
from neurobase.config import get_settings
from neurobase.embeddings import embed_query

ROOT = Path(__file__).parent.parent
QUESTIONS = ROOT / "samples" / "rag_eval.json"
RESULTS = ROOT / "results" / "rag_evaluation.json"
API_URL = os.environ.get("NEUROBASE_API_URL", "http://127.0.0.1:8010")

TOP_K = 3  # context precision costs one model call per passage
METRIC_TIMEOUT_SECONDS = 150
RUN_TIMEOUT_SECONDS = 15 * 60
# RAGAS prompts hold long examples, so they do not fit the context used for answering.
JUDGE_CONTEXT_TOKENS = 8192
JUDGE_OUTPUT_TOKENS = 3000


class LocalJudge(InstructorBaseRagasLLM):
    """Lets RAGAS use the project's structured output, which Ollama enforces as a grammar."""

    def __init__(self, model) -> None:
        self.model = model
        self.calls = 0

    def generate(self, prompt, response_model):
        raise NotImplementedError("Only asynchronous scoring is used.")

    async def agenerate(self, prompt, response_model):
        self.calls += 1
        # The RAGAS prompt already explains the schema. With thinking on, this model reasoned until
        # its output limit on nearly every RAGAS prompt, which took 40 s a call.
        return await generate_structured(
            self.model,
            [{"role": "user", "content": prompt}],
            response_model,
            think=False,
            explain_schema=False,
        )


class LocalEmbedding(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        raise NotImplementedError("Only asynchronous scoring is used.")

    async def aembed_text(self, text, **kwargs):
        return await embed_query(text)


async def upload(api: httpx.AsyncClient, path: Path) -> dict:
    response = await api.post("/documents", files={"file": (path.name, path.read_bytes())})
    if response.status_code == httpx.codes.CONFLICT:
        raise SystemExit(f"{path.name} is already uploaded. Delete it first.")
    response.raise_for_status()
    document = response.json()
    while document["status"] in {"pending", "processing"}:
        await asyncio.sleep(0.3)
        document = (await api.get(f"/documents/{document['id']}")).json()
    print(f"{path.name}: {document['status']}, category {document['suggested_category']}")
    return document


async def collect_answers(questions: list[dict]) -> list[dict]:
    rows = []
    async with httpx.AsyncClient(base_url=API_URL, timeout=200) as api:
        ids: list[str] = []
        try:
            for name in sorted({q["file"] for q in questions if q["file"]}):
                ids.append((await upload(api, ROOT / "samples" / name))["id"])
            for question in questions:
                reply = await api.post("/ask", json={"query": question["question"], "top_k": TOP_K})
                body = reply.json()
                if reply.is_error:
                    rows.append({**question, "error": body.get("detail"), "metrics": {}})
                    continue
                kept = ("answer", "sufficient_evidence", "retrieval_ms", "generation_ms",
                        "prompt_tokens", "output_tokens", "tokens_per_second")  # fmt: skip
                rows.append(
                    {
                        **question,
                        **{key: body[key] for key in kept},
                        "contexts": [p["text"] for p in body["passages"]],
                        "metrics": {},
                    }
                )
                print(f"answered: {question['question']}", flush=True)
        finally:
            for document_id in ids:
                await api.delete(f"/documents/{document_id}")
    return rows


async def score(rows: list[dict]) -> dict:
    model = (await build_chat_model()).model_copy(
        update={"num_ctx": JUDGE_CONTEXT_TOKENS, "num_predict": JUDGE_OUTPUT_TOKENS}
    )
    judge = LocalJudge(model)
    metrics = {
        "faithfulness": (Faithfulness(llm=judge), ("user_input", "response", "retrieved_contexts")),
        "answer_relevancy": (
            # One generated question instead of three, to limit model calls.
            AnswerRelevancy(llm=judge, embeddings=LocalEmbedding(), strictness=1),
            ("user_input", "response"),
        ),
        "context_precision": (
            ContextPrecision(llm=judge),
            ("user_input", "reference", "retrieved_contexts"),
        ),
        "context_recall": (
            ContextRecall(llm=judge),
            ("user_input", "reference", "retrieved_contexts"),
        ),
    }
    started = time.monotonic()
    for row in rows:
        fields = {
            "user_input": row["question"],
            "response": row.get("answer"),
            "reference": row["reference"],
            "retrieved_contexts": row.get("contexts"),
        }
        for name, (metric, needed) in metrics.items():
            result = await score_one(row, metric, {key: fields[key] for key in needed}, started)
            row["metrics"][name] = result
            print(f"{name}: {result['value']} {result.get('reason', '')}", flush=True)
    return {"judge_calls": judge.calls, "scoring_seconds": round(time.monotonic() - started)}


async def score_one(row: dict, metric, fields: dict, started: float) -> dict:
    if row.get("error"):
        return {"value": None, "reason": "no answer was produced"}
    if row["reference"] is None:
        return {"value": None, "reason": "not applicable: unanswerable question"}
    if not row["sufficient_evidence"] and "response" in fields:
        return {"value": None, "reason": "not applicable: the answer was a refusal"}
    remaining = RUN_TIMEOUT_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        return {"value": None, "reason": "skipped: run time limit"}
    try:
        async with asyncio.timeout(min(METRIC_TIMEOUT_SECONDS, remaining)):
            value = (await metric.ascore(**fields)).value
    except TimeoutError:
        return {"value": None, "reason": "failed: timed out"}
    except Exception as exc:
        return {"value": None, "reason": f"failed: {type(exc).__name__}: {str(exc)[:150]}"}
    if value is None or math.isnan(value):
        return {"value": None, "reason": "failed: RAGAS returned no score"}
    return {"value": round(float(value), 3)}


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for name in rows[0]["metrics"]:
        values = [row["metrics"][name]["value"] for row in rows]
        scored = [v for v in values if v is not None]
        summary[name] = {
            "mean": round(statistics.mean(scored), 3) if scored else None,
            "scored": len(scored),
            "unavailable": len(values) - len(scored),
        }
    return summary


async def main() -> None:
    rows = await collect_answers(json.loads(QUESTIONS.read_text(encoding="utf-8")))
    cost = await score(rows)
    for row in rows:
        row.pop("contexts", None)
    report = {
        "date": date.today().isoformat(),
        "model": get_settings().llm_model,
        "judge": get_settings().llm_model,
        "top_k": TOP_K,
        **cost,
        "summary": summarize(rows),
        "questions": rows,
    }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({**cost, **report["summary"]}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
