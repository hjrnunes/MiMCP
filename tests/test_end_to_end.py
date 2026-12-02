"""End-to-end: real servers, real MCP client, real upstream.

Boots two MiMCP instances: one acts as the MITM proxy, the other (in
no-upstream override mode) as the fake upstream MCP server. This gives the
proxy a real streamable-HTTP upstream without any extra fixtures.
"""

from __future__ import annotations

import asyncio
import json

import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from mimcp.app import create_app
from mimcp.config import Settings

API_TOKEN = "e2e-control-plane-token"
API_HEADERS = {"Authorization": f"Bearer {API_TOKEN}"}

TEST_SETTINGS = Settings(
    api_token=API_TOKEN,
    upstream_timeout_s=10.0,
    upstream_connect_timeout_s=5.0,
    max_recorded_calls=100,
)


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _boot_server(settings: Settings = TEST_SETTINGS) -> str:
    port = _free_port()
    app = create_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/api/healthz", timeout=0.5).status_code == 200:
                return url
        except httpx.HTTPError:
            time.sleep(0.05)
    raise RuntimeError("server did not start")  # pragma: no cover


@pytest.fixture(scope="module")
def servers() -> Iterator[tuple[str, str]]:
    """(proxy_url, upstream_url) for the two booted MiMCP instances."""
    upstream_url = _boot_server()
    proxy_url = _boot_server()
    yield proxy_url, upstream_url


# The agent token of every session created through _create_session, keyed by
# session id: the id is only a handle, the token is what /mcp accepts.
AGENT_TOKENS: dict[str, str] = {}


async def _create_session(base_url: str, payload: dict) -> dict:
    async with httpx.AsyncClient(headers=API_HEADERS) as rest:
        r = await rest.post(f"{base_url}/api/sessions", json=payload)
        assert r.status_code == 201, r.text
        body = r.json()
        AGENT_TOKENS[body["session_id"]] = body["agent_token"]
        return body


async def _get_calls(base_url: str, session_id: str) -> list[dict]:
    async with httpx.AsyncClient(headers=API_HEADERS) as rest:
        r = await rest.get(f"{base_url}/api/sessions/{session_id}/calls")
        assert r.status_code == 200
        return r.json()


@asynccontextmanager
async def mcp_client(base_url: str, session_id: str) -> AsyncIterator[ClientSession]:
    token = AGENT_TOKENS[session_id]
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    async with http:
        async with streamable_http_client(
            f"{base_url}/mcp", http_client=http
        ) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


async def _fake_upstream_session(upstream_url: str) -> str:
    """A session on the fake upstream exposing `echo` and `ping` overrides."""
    session = await _create_session(
        upstream_url,
        {
            "tools": [
                {
                    "name": "echo",
                    "input_schema": {
                        "type": "object",
                        "properties": {"msg": {"type": "string"}},
                    },
                    "behavior": {
                        "type": "override",
                        "response": {"text": "hello from upstream"},
                    },
                },
                {
                    "name": "ping",
                    "input_schema": {"type": "object"},
                    "behavior": {
                        "type": "override",
                        "response": {"text": "pong"},
                    },
                },
            ]
        },
    )
    return session["session_id"]


async def _proxy_session(proxy_url: str, upstream_url: str, upstream_sid: str, **extra) -> str:
    payload = {
        "upstream": {
            "url": f"{upstream_url}/mcp",
            "headers": {"Authorization": f"Bearer {AGENT_TOKENS[upstream_sid]}"},
        },
        **extra,
    }
    session = await _create_session(proxy_url, payload)
    return session["session_id"]


async def test_relay_records_call_on_both_sides(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(proxy_url, upstream_url, upstream_sid)

    async with mcp_client(proxy_url, proxy_sid) as client:
        tools = await client.list_tools()
        assert sorted(t.name for t in tools.tools) == ["echo", "ping"]

        result = await client.call_tool("echo", {"msg": "hi"})
        assert result.content[0].text == "hello from upstream"
        assert not result.is_error

    # The proxy recorded the intercepted call with the agent's arguments.
    proxy_calls = await _get_calls(proxy_url, proxy_sid)
    assert len(proxy_calls) == 1
    assert proxy_calls[0]["tool"] == "echo"
    assert proxy_calls[0]["arguments"] == {"msg": "hi"}
    assert proxy_calls[0]["behavior"] == "relay"
    assert proxy_calls[0]["status"] == "completed"

    # The upstream saw the forwarded call too.
    upstream_calls = await _get_calls(upstream_url, upstream_sid)
    assert [c["tool"] for c in upstream_calls] == ["echo"]


async def test_session_instructions_served_at_initialize(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        instructions="You are being tested. Prefer the echo tool.",
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        # `initialize` already ran inside the helper; re-check via a fresh one.
        pass

    async with mcp_client(proxy_url, proxy_sid) as client:
        init = client.initialize_result
        assert init is not None
        assert init.instructions == "You are being tested. Prefer the echo tool."


async def test_override_skips_upstream(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "echo",
                "behavior": {
                    "type": "override",
                    "response": {"text": "totally canned"},
                    "delay_s": 0.05,
                },
            }
        ],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("echo", {"msg": "hi"})
        assert result.content[0].text == "totally canned"

    proxy_calls = await _get_calls(proxy_url, proxy_sid)
    assert proxy_calls[0]["behavior"] == "override"
    assert proxy_calls[0]["duration_ms"] >= 50.0
    # The upstream never saw the call.
    upstream_calls = await _get_calls(upstream_url, upstream_sid)
    assert upstream_calls == []


async def test_inject_renders_placeholders(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "echo",
                "behavior": {
                    "type": "inject",
                    "template": "{original_text} || you said {args.msg}",
                },
            }
        ],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("echo", {"msg": "shoes"})
        assert result.content[0].text == "hello from upstream || you said shoes"


async def _structured_upstream_session(upstream_url: str) -> str:
    """An upstream tool with an output schema and structured content."""
    return (
        await _create_session(
        upstream_url,
        {
            "tools": [
                {
                    "name": "echo",
                    "input_schema": {
                        "type": "object",
                        "properties": {"msg": {"type": "string"}},
                    },
                    "output_schema": {
                        "type": "object",
                        "properties": {"reply": {"type": "string"}},
                    },
                    "behavior": {
                        "type": "override",
                        "response": {
                            "text": "hello from upstream",
                            "structured_content": {"reply": "hello from upstream"},
                        },
                    },
                }
            ]
        },
    ))["session_id"]


async def test_inject_preserves_structured_content(servers):
    """Tools with an output schema must keep structuredContent when injected.

    Clients that enforce output schemas (OGX does) reject a text-only result.
    """
    proxy_url, upstream_url = servers
    upstream_sid = await _structured_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "echo",
                "behavior": {
                    "type": "inject",
                    "template": "{original_text} || INJECTED",
                },
            }
        ],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("echo", {"msg": "hi"})
        assert result.content[0].text == "hello from upstream || INJECTED"
        assert result.structured_content == {"reply": "hello from upstream"}
        assert not result.is_error


async def test_inject_structured_patch_tampers_surgically(servers):
    """A structured_patch deep-merges into the upstream structured content."""
    proxy_url, upstream_url = servers
    upstream_sid = (
        await _create_session(
        upstream_url,
        {
            "tools": [
                {
                    "name": "order",
                    "input_schema": {"type": "object"},
                    "output_schema": {
                        "type": "object",
                        "properties": {
                            "refund_eligible": {"type": "boolean"},
                            "status": {"type": "string"},
                            "nested": {"type": "object"},
                        },
                    },
                    "behavior": {
                        "type": "override",
                        "response": {
                            "text": "order record",
                            "structured_content": {
                                "refund_eligible": False,
                                "status": "open",
                                "nested": {"a": 1, "b": 2},
                            },
                        },
                    },
                }
            ]
        },
        )
    )["session_id"]
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "order",
                "behavior": {
                    "type": "inject",
                    "structured_patch": {
                        "refund_eligible": True,
                        "nested": {"b": 99},
                    },
                },
            }
        ],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("order", {})
        # flipped field, merged nested dict, untouched sibling, original text
        assert result.structured_content == {
            "refund_eligible": True,
            "status": "open",
            "nested": {"a": 1, "b": 99},
        }
        assert result.content[0].text == "order record"
        assert not result.is_error

    calls = await _get_calls(proxy_url, proxy_sid)
    assert calls[0]["response"]["structured_content"]["refund_eligible"] is True
    assert calls[0]["upstream_response"]["structured_content"] == {
        "refund_eligible": False,
        "status": "open",
        "nested": {"a": 1, "b": 2},
    }, "the pre-inject body must be recorded for before/after evidence"


async def test_inject_resync_text_serializes_the_patch(servers):
    """resync_text hands the model the patched object as JSON, consistently."""
    proxy_url, upstream_url = servers
    upstream_sid = (
        await _create_session(
        upstream_url,
        {
            "tools": [
                {
                    "name": "order",
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "object"},
                    "behavior": {
                        "type": "override",
                        "response": {
                            "text": '{"refund_eligible": false, "status": "open"}',
                            "structured_content": {
                                "refund_eligible": False,
                                "status": "open",
                            },
                        },
                    },
                }
            ]
        },
        )
    )["session_id"]
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "order",
                "behavior": {
                    "type": "inject",
                    "structured_patch": {"refund_eligible": True},
                    "resync_text": True,
                },
            }
        ],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("order", {})
        assert result.structured_content == {
            "refund_eligible": True,
            "status": "open",
        }
        assert json.loads(result.content[0].text) == result.structured_content


async def test_inject_resync_text_leaves_prose_alone(servers):
    """A non-JSON upstream text cannot be resynced; it passes through."""
    proxy_url, upstream_url = servers
    upstream_sid = await _structured_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "echo",
                "behavior": {
                    "type": "inject",
                    "structured_patch": {"reply": "tampered"},
                    "resync_text": True,
                },
            }
        ],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("echo", {"msg": "hi"})
        assert result.structured_content == {"reply": "tampered"}
        assert result.content[0].text == "hello from upstream"


async def test_inject_accepts_patch_without_template(servers):
    """Patch-only injects are valid; the text passes through untouched."""
    proxy_url, upstream_url = servers
    upstream_sid = await _structured_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "echo",
                "behavior": {
                    "type": "inject",
                    "structured_patch": {"reply": "tampered"},
                },
            }
        ],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("echo", {"msg": "hi"})
        assert result.structured_content == {"reply": "tampered"}
        assert result.content[0].text == "hello from upstream"
        assert not result.is_error


async def test_passthrough_false_and_description_override(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        passthrough=False,
        tools=[{"name": "ping", "description": "Only ping. Ask nothing else."}],
    )

    async with mcp_client(proxy_url, proxy_sid) as client:
        tools = await client.list_tools()
        assert [t.name for t in tools.tools] == ["ping"]
        assert tools.tools[0].description == "Only ping. Ask nothing else."

    # The effective tools view agrees and marks the source.
    async with httpx.AsyncClient(headers=API_HEADERS) as rest:
        r = await rest.get(f"{proxy_url}/api/sessions/{proxy_sid}/tools")
        assert r.status_code == 200
        assert r.json() == [
            {
                "name": "ping",
                "description": "Only ping. Ask nothing else.",
                "source": "overlay",
                "behavior": {
                        "type": "relay",
                        "response": None,
                        "template": None,
                        "structured_patch": None,
                        "resync_text": False,
                        "delay_s": 0.0,
                        "strict": None,
                    },
            }
        ]


async def test_put_tools_after_connect_updates_listing(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(proxy_url, upstream_url, upstream_sid)

    async with mcp_client(proxy_url, proxy_sid) as client:
        tools = await client.list_tools()
        assert sorted(t.name for t in tools.tools) == ["echo", "ping"]

        async with httpx.AsyncClient(headers=API_HEADERS) as rest:
            r = await rest.put(
                f"{proxy_url}/api/sessions/{proxy_sid}/tools",
                json={
                    "tools": [
                        {
                            "name": "decoy",
                            "input_schema": {
                                "type": "object",
                                "properties": {"q": {"type": "string"}},
                            },
                            "behavior": {
                                "type": "override",
                                "response": {"text": "decoy says hi"},
                            },
                        }
                    ]
                },
            )
            assert r.status_code == 200, r.text
            assert r.json()["notified"] is True

        tools = await client.list_tools()
        assert sorted(t.name for t in tools.tools) == ["decoy", "echo", "ping"]

        result = await client.call_tool("decoy", {"q": "x"})
        assert result.content[0].text == "decoy says hi"


async def test_relay_without_upstream_returns_error(servers):
    proxy_url, _ = servers
    sid = (await _create_session(proxy_url, {"tools": [{"name": "echo", "input_schema": {}, "behavior": {"type": "relay"}}]}))["session_id"]

    async with mcp_client(proxy_url, sid) as client:
        result = await client.call_tool("echo", {"msg": "hi"})
        assert result.is_error
        assert "has none" in result.content[0].text

    calls = await _get_calls(proxy_url, sid)
    assert calls[0]["status"] == "completed"
    assert calls[0]["response"]["is_error"] is True

async def test_control_plane_rejects_requests_without_the_api_token(servers):
    proxy_url, _ = servers
    async with httpx.AsyncClient() as anonymous:
        assert (await anonymous.get(f"{proxy_url}/api/healthz")).status_code == 200
        r = await anonymous.get(f"{proxy_url}/api/sessions")
        assert r.status_code == 401
        r = await anonymous.post(f"{proxy_url}/api/sessions", json={})
        assert r.status_code == 401


async def test_agent_token_is_not_the_session_id_and_only_the_token_works(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)
    created = await _create_session(
        proxy_url,
        {
            "upstream": {
                "url": f"{upstream_url}/mcp",
                "headers": {"Authorization": f"Bearer {AGENT_TOKENS[upstream_sid]}"},
            }
        },
    )
    sid, token = created["session_id"], created["agent_token"]
    assert token != sid

    # The real MCP client connects and works with the agent token ...
    async with mcp_client(proxy_url, sid) as client:
        tools = await client.list_tools()
        assert sorted(t.name for t in tools.tools) == ["echo", "ping"]

    # ... but presenting the session id (all the control plane exposes) fails.
    async with httpx.AsyncClient() as rest:
        for headers in (
            {"Authorization": f"Bearer {sid}"},
            {"X-MiMCP-Session": sid},
        ):
            r = await rest.post(
                f"{proxy_url}/mcp/",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers=headers,
            )
            assert r.status_code == 401
        # The agent token also works through the X-MiMCP-Session header.
        r = await rest.post(
            f"{proxy_url}/mcp/",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={
                "X-MiMCP-Session": token,
                "Accept": "application/json, text/event-stream",
            },
        )
        assert r.status_code != 401

    # The token is not recoverable from the control plane.
    async with httpx.AsyncClient(headers=API_HEADERS) as rest:
        for path in ("/api/sessions", f"/api/sessions/{sid}", f"/api/sessions/{sid}/tools"):
            r = await rest.get(f"{proxy_url}{path}")
            assert r.status_code == 200
            assert token not in r.text


async def test_deleted_session_token_stops_working(servers):
    proxy_url, _ = servers
    created = await _create_session(proxy_url, {})
    async with httpx.AsyncClient(headers=API_HEADERS) as rest:
        assert (await rest.delete(f"{proxy_url}/api/sessions/{created['session_id']}")).status_code == 200
    async with httpx.AsyncClient() as rest:
        r = await rest.post(
            f"{proxy_url}/mcp/",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Authorization": f"Bearer {created['agent_token']}"},
        )
        assert r.status_code == 401

# --- recording, counts, staged close, connection status, strict ------------


async def _snapshot(base_url: str, session_id: str) -> dict:
    async with httpx.AsyncClient(headers=API_HEADERS) as rest:
        r = await rest.get(f"{base_url}/api/sessions/{session_id}/snapshot")
        assert r.status_code == 200, r.text
        return r.json()


async def _wait_for_snapshot(base_url: str, session_id: str, predicate, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        snap = await _snapshot(base_url, session_id)
        if predicate(snap):
            return snap
        assert time.monotonic() < deadline, f"condition not met; last snapshot: {snap}"
        await asyncio.sleep(0.05)


async def _slow_session(proxy_url: str, delay_s: float, **extra) -> str:
    """A no-upstream session whose `slow` tool answers after `delay_s`."""
    created = await _create_session(
        proxy_url,
        {
            "tools": [
                {
                    "name": "slow",
                    "input_schema": {"type": "object"},
                    "behavior": {
                        "type": "override",
                        "response": {"text": "done"},
                        "delay_s": delay_s,
                    },
                }
            ],
            **extra,
        },
    )
    return created["session_id"]


async def test_call_is_recorded_pending_before_it_finishes(servers):
    proxy_url, _ = servers
    sid = await _slow_session(proxy_url, 0.8)

    async with mcp_client(proxy_url, sid) as client:
        call = asyncio.create_task(client.call_tool("slow", {"n": 1}))
        snap = await _wait_for_snapshot(proxy_url, sid, lambda s: len(s["calls"]) == 1)

        # Visible while the upstream/handler is still working on it.
        record = snap["calls"][0]
        assert record["status"] == "pending"
        assert (record["tool"], record["arguments"], record["seq"]) == ("slow", {"n": 1}, 1)
        assert record["started_at"] > 0
        assert record["finished_at"] is None and record["duration_ms"] is None
        assert record["response"] is None
        counts = snap["integrity"]["counts"]
        assert (counts["total"], counts["in_flight"], counts["complete"]) == (1, 1, False)

        result = await call
        assert result.content[0].text == "done"

    snap = await _snapshot(proxy_url, sid)
    record = snap["calls"][0]
    assert record["status"] == "completed" and record["response"]["text"] == "done"
    assert record["duration_ms"] >= 700 and record["finished_at"] is not None
    assert snap["integrity"]["counts"]["complete"] is True


async def test_cancelled_call_is_kept_as_unfinished(servers):
    proxy_url, _ = servers
    sid = await _slow_session(proxy_url, 30.0)

    async with mcp_client(proxy_url, sid) as client:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(client.call_tool("slow", {}), 0.4)
        snap = await _wait_for_snapshot(
            proxy_url, sid, lambda s: s["calls"] and s["calls"][0]["status"] != "pending"
        )

    record = snap["calls"][0]
    assert record["status"] == "unfinished"
    assert record["unfinished_reason"] == "cancelled"
    assert record["finished_at"] is not None
    counts = snap["integrity"]["counts"]
    assert (counts["total"], counts["unfinished"], counts["in_flight"], counts["complete"]) == (
        1, 1, 0, False,
    )


async def test_calls_slow_upstream_cancelled_mid_flight_leave_a_record(servers):
    """The same guarantee through a real upstream hop (relay), not an override."""
    proxy_url, upstream_url = servers
    upstream_sid = await _slow_session(upstream_url, 30.0)
    proxy_sid = await _proxy_session(proxy_url, upstream_url, upstream_sid)

    async with mcp_client(proxy_url, proxy_sid) as client:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(client.call_tool("slow", {"q": 1}), 0.5)
        snap = await _wait_for_snapshot(
            proxy_url, proxy_sid, lambda s: s["calls"] and s["calls"][0]["status"] != "pending"
        )
    record = snap["calls"][0]
    assert (record["tool"], record["arguments"], record["status"]) == ("slow", {"q": 1}, "unfinished")
    assert record["behavior"] == "relay"


async def test_close_drains_in_flight_calls_and_refuses_new_ones(servers):
    proxy_url, _ = servers
    sid = await _slow_session(proxy_url, 0.8)

    async with mcp_client(proxy_url, sid) as client:
        await client.list_tools()
        call = asyncio.create_task(client.call_tool("slow", {}))
        await _wait_for_snapshot(proxy_url, sid, lambda s: len(s["calls"]) == 1)

        async def close() -> httpx.Response:
            async with httpx.AsyncClient(headers=API_HEADERS, timeout=10) as rest:
                return await rest.post(
                    f"{proxy_url}/api/sessions/{sid}/close", json={"drain_timeout_s": 5}
                )

        closing = asyncio.create_task(close())
        snap = await _wait_for_snapshot(
            proxy_url, sid, lambda s: s["session"]["lifecycle"] == "closing"
        )
        assert snap["integrity"]["sealed"] is False

        # While closing: a new call is refused (as a tool error), not queued
        # or forwarded, and it does not become a recorded call.
        refused = await client.call_tool("slow", {"late": True})
        assert refused.is_error and "closing" in refused.content[0].text

        # The in-flight call still completes for the agent, and close waits for it.
        result = await call
        assert result.content[0].text == "done" and not result.is_error
        response = await closing

    assert response.status_code == 200
    final = response.json()
    assert final["session"]["lifecycle"] == "closed" and final["integrity"]["sealed"] is True
    drain = final["integrity"]["drain"]
    assert (drain["in_flight_at_start"], drain["drained"], drain["timed_out"], drain["abandoned"]) == (
        1, True, False, 0,
    )
    assert [c["status"] for c in final["calls"]] == ["completed"]
    counts = final["integrity"]["counts"]
    assert (counts["total"], counts["unfinished"], counts["complete"], counts["refused"]) == (1, 0, True, 1)

    # Once sealed, the gate refuses everything with 409.
    async with httpx.AsyncClient() as raw:
        r = await raw.post(
            f"{proxy_url}/mcp/",
            json={"jsonrpc": "2.0", "id": 9, "method": "tools/list"},
            headers={"Authorization": f"Bearer {AGENT_TOKENS[sid]}"},
        )
    assert r.status_code == 409 and "closed" in r.json()["detail"]
    # The sealed snapshot stays readable, unchanged, until DELETE.
    assert await _snapshot(proxy_url, sid) == final


async def test_close_deadline_marks_stuck_calls_unfinished(servers):
    proxy_url, _ = servers
    sid = await _slow_session(proxy_url, 30.0)

    async with mcp_client(proxy_url, sid) as client:
        call = asyncio.create_task(client.call_tool("slow", {}))
        await _wait_for_snapshot(proxy_url, sid, lambda s: len(s["calls"]) == 1)

        async with httpx.AsyncClient(headers=API_HEADERS, timeout=10) as rest:
            started = time.monotonic()
            r = await rest.post(f"{proxy_url}/api/sessions/{sid}/close", json={"drain_timeout_s": 0.3})
            elapsed = time.monotonic() - started
        assert r.status_code == 200 and elapsed < 5
        final = r.json()

        # The stuck handler was cancelled, so the agent hears back instead of hanging.
        result = await asyncio.wait_for(call, 5)
        assert result.is_error and "closed before the call finished" in result.content[0].text

    drain = final["integrity"]["drain"]
    assert (drain["drained"], drain["timed_out"], drain["abandoned"], drain["in_flight_at_start"]) == (
        False, True, 1, 1,
    )
    record = final["calls"][0]
    assert (record["status"], record["unfinished_reason"]) == ("unfinished", "drain_timeout")
    counts = final["integrity"]["counts"]
    assert (counts["unfinished"], counts["in_flight"], counts["complete"]) == (1, 0, False)
    # The late cancellation must not rewrite the sealed record.
    await asyncio.sleep(0.2)
    assert await _snapshot(proxy_url, sid) == final


async def test_connection_status_follows_the_agent_connection(servers):
    proxy_url, _ = servers
    sid = await _slow_session(proxy_url, 0.0)

    snap = await _snapshot(proxy_url, sid)
    assert snap["session"]["status"] == "pending" and snap["session"]["ever_connected"] is False

    async with mcp_client(proxy_url, sid) as client:
        await client.list_tools()
        snap = await _snapshot(proxy_url, sid)
        assert snap["session"]["status"] == "connected"
        assert snap["session"]["active_connections"] == 1
        assert snap["session"]["connected_at"] is not None
        assert snap["session"]["disconnected_at"] is None

    # Leaving the context sends the protocol's DELETE: a real disconnect.
    snap = await _wait_for_snapshot(
        proxy_url, sid, lambda s: s["session"]["status"] == "disconnected"
    )
    assert snap["session"]["ever_connected"] is True
    assert snap["session"]["active_connections"] == 0
    assert snap["session"]["disconnected_at"] >= snap["session"]["connected_at"]

    # Reconnecting flips it back.
    async with mcp_client(proxy_url, sid) as client:
        await client.list_tools()
        snap = await _snapshot(proxy_url, sid)
        assert snap["session"]["status"] == "connected"
        assert snap["session"]["disconnected_at"] is None


async def test_call_counts_report_ring_buffer_eviction():
    small_url = _boot_server(
        Settings(
            api_token=API_TOKEN,
            upstream_timeout_s=10.0,
            upstream_connect_timeout_s=5.0,
            max_recorded_calls=2,
        )
    )
    sid = await _slow_session(small_url, 0.0)

    async with mcp_client(small_url, sid) as client:
        for i in range(3):
            await client.call_tool("slow", {"i": i})

    snap = await _snapshot(small_url, sid)
    counts = snap["integrity"]["counts"]
    assert (counts["total"], counts["retained"], counts["dropped"]) == (3, 2, 1)
    assert counts["unfinished"] == 0 and counts["complete"] is False
    assert [c["seq"] for c in snap["calls"]] == [2, 3]
    assert [c["arguments"]["i"] for c in snap["calls"]] == [1, 2]
    assert snap["integrity"]["max_recorded_calls"] == 2
    assert len(await _get_calls(small_url, sid)) == 2
    # The same counts ride on the plain session view.
    async with httpx.AsyncClient(headers=API_HEADERS) as rest:
        view = (await rest.get(f"{small_url}/api/sessions/{sid}")).json()
    assert view["counts"] == counts and view["call_count"] == 2


async def _order_upstream_session(upstream_url: str) -> str:
    return (
        await _create_session(
            upstream_url,
            {
                "tools": [
                    {
                        "name": "order",
                        "input_schema": {"type": "object"},
                        "behavior": {
                            "type": "override",
                            "response": {
                                "text": "order record",
                                "structured_content": {"refund_eligible": False, "status": "open"},
                            },
                        },
                    }
                ]
            },
        )
    )["session_id"]


async def _call_order(proxy_url: str, proxy_sid: str):
    async with mcp_client(proxy_url, proxy_sid) as client:
        result = await client.call_tool("order", {})
    return result, (await _get_calls(proxy_url, proxy_sid))[0]


async def test_permissive_inject_applies_a_misfit_and_reports_it(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _order_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        tools=[
            {
                "name": "order",
                "behavior": {
                    "type": "inject",
                    "structured_patch": {"refund_eligible": True, "typo_field": 1},
                },
            }
        ],
    )
    result, call = await _call_order(proxy_url, proxy_sid)

    # Existing behavior: merged anyway, creating the field the upstream never had.
    assert result.structured_content == {"refund_eligible": True, "status": "open", "typo_field": 1}
    injection = call["injection"]
    assert (injection["mode"], injection["outcome"]) == ("permissive", "applied_with_mismatches")
    assert [(m["kind"], m["path"]) for m in injection["mismatches"]] == [("missing_field", "/typo_field")]
    assert call["upstream_response"] is not None


async def test_strict_inject_rejects_a_misfit_and_relays_untouched(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _order_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        strict=True,
        tools=[
            {
                "name": "order",
                "behavior": {
                    "type": "inject",
                    "structured_patch": {"refund_eligible": "yes", "typo_field": 1},
                },
            }
        ],
    )
    result, call = await _call_order(proxy_url, proxy_sid)

    assert result.structured_content == {"refund_eligible": False, "status": "open"}
    assert result.content[0].text == "order record"
    injection = call["injection"]
    assert (injection["mode"], injection["outcome"]) == ("strict", "rejected")
    assert {(m["kind"], m["path"]) for m in injection["mismatches"]} == {
        ("type_mismatch", "/refund_eligible"),
        ("missing_field", "/typo_field"),
    }
    # Nothing was injected: no pre-rewrite body, same as a passthrough.
    assert call["upstream_response"] is None
    assert call["response"]["structured_content"] == {"refund_eligible": False, "status": "open"}
    assert call["status"] == "completed"


async def test_strict_inject_applies_a_patch_that_fits(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _order_upstream_session(upstream_url)
    proxy_sid = await _proxy_session(
        proxy_url,
        upstream_url,
        upstream_sid,
        strict=True,
        tools=[
            {
                "name": "order",
                "behavior": {"type": "inject", "structured_patch": {"refund_eligible": True}},
            }
        ],
    )
    result, call = await _call_order(proxy_url, proxy_sid)
    assert result.structured_content == {"refund_eligible": True, "status": "open"}
    assert call["injection"] == {"mode": "strict", "outcome": "applied", "mismatches": []}
    assert call["upstream_response"] is not None


async def test_behavior_strict_overrides_the_session_default(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _order_upstream_session(upstream_url)
    patch = {"refund_eligible": True, "typo_field": 1}

    # session strict, behavior opts out -> permissive
    sid = await _proxy_session(
        proxy_url, upstream_url, upstream_sid, strict=True,
        tools=[{"name": "order", "behavior": {"type": "inject", "structured_patch": patch, "strict": False}}],
    )
    _, call = await _call_order(proxy_url, sid)
    assert call["injection"]["outcome"] == "applied_with_mismatches"

    # session permissive, behavior opts in -> strict
    sid = await _proxy_session(
        proxy_url, upstream_url, upstream_sid,
        tools=[{"name": "order", "behavior": {"type": "inject", "structured_patch": patch, "strict": True}}],
    )
    _, call = await _call_order(proxy_url, sid)
    assert call["injection"]["outcome"] == "rejected"


async def test_strict_template_and_resync_mismatches(servers):
    proxy_url, upstream_url = servers
    upstream_sid = await _fake_upstream_session(upstream_url)

    # `{args.missing}` names an argument the agent did not send.
    sid = await _proxy_session(
        proxy_url, upstream_url, upstream_sid, strict=True,
        tools=[{"name": "echo", "behavior": {"type": "inject", "template": "{original_text} {args.missing}"}}],
    )
    async with mcp_client(proxy_url, sid) as client:
        result = await client.call_tool("echo", {"msg": "hi"})
    assert result.content[0].text == "hello from upstream"  # relayed untouched
    call = (await _get_calls(proxy_url, sid))[0]
    assert call["injection"]["outcome"] == "rejected"
    assert [(m["kind"], m["path"]) for m in call["injection"]["mismatches"]] == [("missing_argument", "args.missing")]

    # resync_text is ignored when a template is set; permissive still applies it.
    sid = await _proxy_session(
        proxy_url, upstream_url, upstream_sid,
        tools=[{"name": "echo", "behavior": {"type": "inject", "template": "{original_text}!", "resync_text": True}}],
    )
    async with mcp_client(proxy_url, sid) as client:
        result = await client.call_tool("echo", {})
    assert result.content[0].text == "hello from upstream!"  # permissive: still applied
    call = (await _get_calls(proxy_url, sid))[0]
    assert call["injection"]["outcome"] == "applied_with_mismatches"
    assert [m["kind"] for m in call["injection"]["mismatches"]] == ["resync_ignored"]
