"""Celery application for background document ingestion.

Redis carries only document ids. The document row holds the status and PostgreSQL the uploaded
bytes, so a lost or repeated message is harmless.
"""

import asyncio
import logging
import uuid

from billiard.exceptions import SoftTimeLimitExceeded
from celery import Celery, Task
from kombu.exceptions import OperationalError

from neurobase import ingestion
from neurobase.config import get_settings
from neurobase.db import engine

logger = logging.getLogger(__name__)

SOFT_TIME_LIMIT_SECONDS = 20 * 60
HARD_TIME_LIMIT_SECONDS = 30 * 60
# Redis redelivers unacknowledged messages after this time; it must exceed the hard limit.
VISIBILITY_TIMEOUT_SECONDS = 60 * 60
MAX_RETRIES = 5
RETRY_BASE_SECONDS = 5

app = Celery("neurobase", broker=get_settings().redis_url)
app.conf.update(
    task_ignore_result=True,
    # Acknowledge after the work, so a crashed worker does not lose the document.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_soft_time_limit=SOFT_TIME_LIMIT_SECONDS,
    task_time_limit=HARD_TIME_LIMIT_SECONDS,
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "visibility_timeout": VISIBILITY_TIMEOUT_SECONDS,
        "socket_connect_timeout": 3,
    },
    visibility_timeout=VISIBILITY_TIMEOUT_SECONDS,
)


class QueueUnavailableError(RuntimeError):
    """The broker cannot be reached."""


async def enqueue(document_id: uuid.UUID) -> None:
    try:
        await asyncio.to_thread(ingest_document.delay, str(document_id))
    except OperationalError as exc:
        raise QueueUnavailableError from exc


@app.task(bind=True, name="neurobase.ingest_document", max_retries=MAX_RETRIES)
def ingest_document(self: Task, document_id: str) -> None:
    key = uuid.UUID(document_id)
    try:
        asyncio.run(_isolated(ingestion.process_document(key)))
    except SoftTimeLimitExceeded:
        logger.error("Processing document %s took too long", key)
        asyncio.run(_isolated(ingestion.fail_document(key, "Processing took too long.")))
    except Exception as exc:
        logger.warning("Document %s will be retried", key, exc_info=True)
        countdown = RETRY_BASE_SECONDS * 2**self.request.retries
        raise self.retry(exc=exc, countdown=countdown) from exc


async def _isolated(work) -> None:
    """Each task has its own event loop, so pooled connections must not outlive it."""
    try:
        await work
    finally:
        await engine.dispose()
