"""Rebuild an optional search index from PostgreSQL: build_index.py elasticsearch|qdrant"""

import argparse
import asyncio

from neurobase import elasticsearch, qdrant
from neurobase.db import engine, session_factory

SERVICES = {"elasticsearch": elasticsearch, "qdrant": qdrant}


async def main(name: str) -> None:
    async with session_factory() as session:
        count = await SERVICES[name].rebuild(session)
    await engine.dispose()
    print(f"Indexed {count} chunks in {name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=SERVICES)
    asyncio.run(main(parser.parse_args().service))
