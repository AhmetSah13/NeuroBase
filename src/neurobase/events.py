"""Progress events sent to the client as server-sent events."""

import json
from collections.abc import Callable
from typing import Any

# Called with an event name and its data.
type Emit = Callable[[str, dict[str, Any]], None]


def to_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
