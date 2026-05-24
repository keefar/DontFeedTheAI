"""OpenAI Chat Completions adapter — request/response transforms."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from src.providers import openai_compat


@pytest.mark.asyncio
async def test_anonymize_chat_request_user_message(mock_llm_empty, tmp_path):
    with patch("src.providers.openai_compat.anonymize", new_callable=AsyncMock) as mock_anon:
        mock_anon.side_effect = lambda text, **_: f"[anon]{text}"
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "scan 10.10.50.5 at contoso.local"},
                {"role": "assistant", "content": "already surrogate text"},
            ],
        }
        out = await openai_compat.anonymize_chat_request(body)
        assert "[anon]" in out["messages"][0]["content"]
        assert out["messages"][1]["content"] == "already surrogate text"
        mock_anon.assert_awaited_once()


@pytest.mark.asyncio
async def test_anonymize_chat_request_tool_message(mock_llm_empty, tmp_path):
    with patch("src.providers.openai_compat.anonymize", new_callable=AsyncMock) as mock_anon:
        mock_anon.return_value = "[anon]tool output"
        body = {"messages": [{"role": "tool", "content": "nmap found 10.0.0.1", "tool_call_id": "x"}]}
        out = await openai_compat.anonymize_chat_request(body)
        assert out["messages"][0]["content"] == "[anon]tool output"
        mock_anon.assert_awaited_once_with("nmap found 10.0.0.1", is_tool_output=True)


def test_deanonymize_chat_response_content_and_tool_args():
    data = {
        "id": "chatcmpl-test",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "connect to [HOST_xkqpzt]",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "ssh [USER_rfkw]@[HOST_xkqpzt]"}),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    with patch("src.providers.openai_compat.deanonymize") as mock_deanon:
        mock_deanon.side_effect = lambda s: s.replace("[HOST_xkqpzt]", "dc01.contoso.local").replace(
            "[USER_rfkw]", "jsmith"
        )
        out = openai_compat.deanonymize_chat_response(data)

    msg = out["choices"][0]["message"]
    assert "dc01.contoso.local" in msg["content"]
    args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
    assert args["command"] == "ssh jsmith@dc01.contoso.local"


def test_upstream_routing_paths():
    from src.providers.routing import upstream_base_for_path

    with patch("src.providers.routing.config") as cfg:
        cfg.ANTHROPIC_API_URL = "https://api.anthropic.com"
        cfg.OPENAI_API_URL = "https://api.openai.com"
        assert upstream_base_for_path("v1/messages") == "https://api.anthropic.com"
        assert upstream_base_for_path("v1/chat/completions") == "https://api.openai.com"
        assert upstream_base_for_path("/v1/chat/completions") == "https://api.openai.com"


# ── emit_chat_completion_sse: streaming shape ────────────────────────────


def _parse_chunks(raw_events: list[str]) -> list[dict]:
    """Pull the JSON payload out of each `data: ...\\n\\n` event."""
    out = []
    for ev in raw_events:
        assert ev.endswith("\n\n"), f"event not terminated: {ev!r}"
        body = ev[len("data: "):-2]
        if body == "[DONE]":
            continue
        out.append(json.loads(body))
    return out


async def _collect(gen) -> list[str]:
    return [c async for c in gen]


@pytest.mark.asyncio
async def test_sse_single_choice_emits_index_zero_throughout():
    """Backward compatible n=1 shape: every chunk reports choices[0].index=0."""
    data = {
        "id": "chatcmpl-test",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello world."},
                "finish_reason": "stop",
            }
        ],
    }
    events = await _collect(openai_compat.emit_chat_completion_sse(data))
    chunks = _parse_chunks(events)
    assert events[-1] == "data: [DONE]\n\n"
    assert chunks, "expected at least one chunk before [DONE]"
    assert all(c["choices"][0]["index"] == 0 for c in chunks)
    # First chunk is the role init, last carries finish_reason.
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_sse_multi_choice_emits_per_choice_index():
    """n>1: each choice's chunks carry its own index — none are dropped."""
    data = {
        "id": "chatcmpl-n2",
        "model": "gpt-4o",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "A"},
             "finish_reason": "stop"},
            {"index": 1, "message": {"role": "assistant", "content": "B"},
             "finish_reason": "length"},
        ],
    }
    chunks = _parse_chunks(await _collect(openai_compat.emit_chat_completion_sse(data)))
    indices = [c["choices"][0]["index"] for c in chunks]
    assert 0 in indices and 1 in indices, "second choice was dropped"
    # Each choice gets its own finish_reason chunk with matching index.
    finishes = [
        (c["choices"][0]["index"], c["choices"][0]["finish_reason"])
        for c in chunks if c["choices"][0]["finish_reason"] is not None
    ]
    assert (0, "stop") in finishes and (1, "length") in finishes


@pytest.mark.asyncio
async def test_sse_multi_choice_respects_upstream_supplied_index():
    """A sparse / non-sequential `index` from upstream is preserved verbatim."""
    data = {
        "id": "chatcmpl-sparse",
        "model": "gpt-4o",
        "choices": [
            {"index": 3, "message": {"role": "assistant", "content": "x"},
             "finish_reason": "stop"},
        ],
    }
    chunks = _parse_chunks(await _collect(openai_compat.emit_chat_completion_sse(data)))
    assert all(c["choices"][0]["index"] == 3 for c in chunks)


@pytest.mark.asyncio
async def test_sse_tool_calls_delta_carries_index_field():
    """Strict accumulators (recent openai-python, LiteLLM) require `index`
    on every entry in `delta.tool_calls` — without it, the accumulator
    can't tell two parallel calls apart."""
    data = {
        "id": "chatcmpl-tc",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}},
                        {"id": "call_2", "type": "function",
                         "function": {"name": "bash", "arguments": "{\"cmd\":\"pwd\"}"}},
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    chunks = _parse_chunks(await _collect(openai_compat.emit_chat_completion_sse(data)))
    tc_deltas = [
        c["choices"][0]["delta"]["tool_calls"]
        for c in chunks if "tool_calls" in c["choices"][0]["delta"]
    ]
    assert tc_deltas, "no tool_calls delta emitted"
    # Single batched delta with both calls (current emit strategy).
    all_calls = tc_deltas[0]
    assert len(all_calls) == 2
    assert all_calls[0]["index"] == 0
    assert all_calls[1]["index"] == 1
    # The id / function payload survives unmodified alongside the new index.
    assert all_calls[0]["id"] == "call_1"
    assert all_calls[1]["function"]["name"] == "bash"


@pytest.mark.asyncio
async def test_sse_empty_choices_emits_only_done():
    data = {"id": "x", "model": "gpt-4o", "choices": []}
    events = await _collect(openai_compat.emit_chat_completion_sse(data))
    assert events == ["data: [DONE]\n\n"]
