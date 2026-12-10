"""Add full-text search and an HNSW vector index to chunks."""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

_WORDS = "asciiword, asciihword, hword_asciipart, word, hword, hword_part"


def upgrade() -> None:
    # Documents and questions can be in either language and there is no language detection, so
    # everything is stemmed in both. Both configurations drop the stop words of both languages;
    # otherwise the Turkish stemmer would index English words such as "the".
    for language in ("english", "turkish"):
        op.execute(
            f"CREATE TEXT SEARCH DICTIONARY neurobase_stop_{language} "
            f"(TEMPLATE = simple, STOPWORDS = {language}, ACCEPT = false)"
        )
    for language in ("english", "turkish"):
        op.execute(f"CREATE TEXT SEARCH CONFIGURATION neurobase_{language} (COPY = {language})")
        op.execute(
            f"ALTER TEXT SEARCH CONFIGURATION neurobase_{language} ALTER MAPPING FOR {_WORDS} "
            f"WITH neurobase_stop_english, neurobase_stop_turkish, {language}_stem"
        )
    op.execute(
        "ALTER TABLE chunks ADD COLUMN search_vector tsvector GENERATED ALWAYS AS ("
        "to_tsvector('neurobase_english', text) || to_tsvector('neurobase_turkish', text)"
        ") STORED"
    )
    op.execute("CREATE INDEX ix_chunks_search_vector ON chunks USING gin (search_vector)")
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX ix_chunks_embedding_hnsw")
    op.execute("ALTER TABLE chunks DROP COLUMN search_vector")
    for language in ("english", "turkish"):
        op.execute(f"DROP TEXT SEARCH CONFIGURATION neurobase_{language}")
    for language in ("english", "turkish"):
        op.execute(f"DROP TEXT SEARCH DICTIONARY neurobase_stop_{language}")
