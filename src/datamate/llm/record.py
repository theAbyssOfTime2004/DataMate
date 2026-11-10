"""Per-question record of the model calls and their reasoning (for /result/logs).

The competition log needs, for each question, the reasoning the model generated, verbatim
and in call order. One question runs in one worker thread, so a thread-local list holds
the calls made while that question is answered.
"""

from __future__ import annotations

import threading
from typing import Any

_local = threading.local()


def start() -> None:
    """Begin recording the calls of the question this thread is answering."""
    _local.calls = []


def stop() -> list[dict[str, Any]]:
    """End recording; the calls made since `start` (empty when nothing was recorded)."""
    calls = getattr(_local, "calls", None)
    _local.calls = None
    return list(calls or [])


def add(call: str, thinking: str | None, cache_hit: bool) -> None:
    calls = getattr(_local, "calls", None)
    if calls is not None:
        calls.append({"call": call, "thinking": thinking, "cache_hit": cache_hit})


def thinking_texts(calls: list[dict[str, Any]]) -> list[str] | None:
    """The reasoning strings in call order; None when no call generated reasoning."""
    texts = [c["thinking"] for c in calls if isinstance(c.get("thinking"), str) and c["thinking"]]
    return texts or None
