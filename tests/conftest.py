"""Integration tests need an empty, disposable PostgreSQL database with pgvector.

Set NEUROBASE_TEST_DATABASE_URL to run them; its tables are emptied. Without it they are skipped.
"""

import os

TEST_DATABASE_URL = os.environ.get("NEUROBASE_TEST_DATABASE_URL")
# Before any neurobase import, because the engine is created at import time. Without a test
# database this points nowhere, so that no test can reach the development data.
os.environ["NEUROBASE_DATABASE_URL"] = (
    TEST_DATABASE_URL or "postgresql+asyncpg://nobody@127.0.0.1:1/none"
)
