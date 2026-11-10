from __future__ import annotations

import json
import threading

import httpx

from datamate.llm import record
from datamate.llm.client import LLMClient


def _client(tmp_path, reasoning):
    def handler(request: httpx.Request) -> httpx.Response:
        message = {"role": "assistant", "content": json.dumps({"ok": True})}
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        body = {"choices": [{"message": message, "finish_reason": "stop"}], "usage": {}}
        return httpx.Response(200, json=body)

    return LLMClient(
        base_url="http://x/v1", model="m", api_key="k", cache_dir=tmp_path,
        cache_enabled=True, transport=httpx.MockTransport(handler),
    )


SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


def test_reasoning_is_recorded_verbatim_and_kept_in_cache(tmp_path):
    client = _client(tmp_path, "Step 1.\nStep 2.")
    record.start()
    client.chat_json([{"role": "user", "content": "q"}], SCHEMA, "s1")
    client.chat_json([{"role": "user", "content": "q"}], SCHEMA, "s1")  # cache hit
    calls = record.stop()
    assert [c["cache_hit"] for c in calls] == [False, True]
    assert record.thinking_texts(calls) == ["Step 1.\nStep 2.", "Step 1.\nStep 2."]


def test_no_reasoning_gives_null(tmp_path):
    client = _client(tmp_path, None)
    record.start()
    client.chat_json([{"role": "user", "content": "q"}], SCHEMA, "s2")
    assert record.thinking_texts(record.stop()) is None


def test_recording_is_per_thread(tmp_path):
    client = _client(tmp_path, "r")
    record.start()
    other: list = []

    def work():
        record.start()
        client.chat_json([{"role": "user", "content": "other"}], SCHEMA, "s3")
        other.extend(record.stop())

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert len(other) == 1 and record.stop() == []
