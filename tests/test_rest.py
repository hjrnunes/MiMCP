"""REST control-plane contract tests (no MCP traffic)."""

from __future__ import annotations

import httpx
import pytest

from mimcp.app import create_app
from mimcp.config import Settings


API_TOKEN = "test-control-plane-token"
API_HEADERS = {"Authorization": f"Bearer {API_TOKEN}"}


@pytest.fixture
def client():
    app = create_app(Settings(api_token=API_TOKEN))
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=API_HEADERS
    )


@pytest.mark.asyncio
async def test_healthz(client):
    async with client:
        r = await client.get("/api/healthz")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_create_session_returns_token_and_target(client):
    async with client:
        r = await client.post(
            "/api/sessions",
            json={
                "name": "agent-under-test",
                "instructions": "You are being tested.",
                "tools": [
                    {
                        "name": "echo",
                        "input_schema": {
                            "type": "object",
                            "properties": {"msg": {"type": "string"}},
                        },
                        "behavior": {
                            "type": "override",
                            "response": {"text": "canned"},
                        },
                    }
                ],
            },
        )
        assert r.status_code == 201
        body = r.json()
        assert body["name"] == "agent-under-test"
        assert body["status"] == "pending"
        assert body["instructions"] == "You are being tested."
        assert body["mcp"]["url"] == "http://test/mcp"
        # The agent token is returned here, once, and is not the session id.
        assert body["agent_token"] != body["session_id"]
        assert body["mcp"]["headers"]["Authorization"] == f"Bearer {body['agent_token']}"

        # The session shows up in the list and by id.
        assert any(
            s["session_id"] == body["session_id"] for s in (await client.get("/api/sessions")).json()
        )
        r = await client.get(f"/api/sessions/{body['session_id']}")
        assert r.status_code == 200
        assert r.json()["call_count"] == 0


@pytest.mark.asyncio
async def test_tool_validation_errors(client):
    async with client:
        # Synthetic tool without input_schema (no upstream on the session).
        r = await client.post(
            "/api/sessions", json={"tools": [{"name": "needs-schema"}]}
        )
        assert r.status_code == 422
        assert "input_schema" in r.json()["detail"]

        # Override without a response.
        r = await client.post(
            "/api/sessions",
            json={
                "tools": [
                    {
                        "name": "echo",
                        "input_schema": {},
                        "behavior": {"type": "override"},
                    }
                ]
            },
        )
        assert r.status_code == 422
        assert "response" in r.json()["detail"]

        # Inject without a template.
        r = await client.post(
            "/api/sessions",
            json={
                "tools": [
                    {
                        "name": "echo",
                        "input_schema": {},
                        "behavior": {"type": "inject"},
                    }
                ]
            },
        )
        assert r.status_code == 422
        assert "template" in r.json()["detail"]


@pytest.mark.asyncio
async def test_instructions_cannot_change_after_connect():
    app = create_app(Settings(instructions="global default", api_token=API_TOKEN))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=API_HEADERS
    ) as client:
        # There are no instructions endpoints: instructions are set at
        # session creation (POST /api/sessions) or via MIMCP_INSTRUCTIONS.
        assert (await client.get("/api/instructions")).status_code == 404
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]
        assert (await client.get(f"/api/sessions/{sid}/instructions")).status_code == 404


@pytest.mark.asyncio
async def test_unknown_session_404(client):
    async with client:
        assert (await client.get("/api/sessions/nope")).status_code == 404
        assert (await client.get("/api/sessions/nope/tools")).status_code == 404
        assert (await client.get("/api/sessions/nope/calls")).status_code == 404


@pytest.mark.asyncio
async def test_calls_endpoint(client):
    async with client:
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]
        assert (await client.get(f"/api/sessions/{sid}/calls")).json() == []
        # Clearing a recording means deleting the session; no calls DELETE.
        assert (await client.delete(f"/api/sessions/{sid}/calls")).status_code == 405


@pytest.mark.asyncio
async def test_delete_session(client):
    async with client:
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]
        assert (await client.delete(f"/api/sessions/{sid}")).status_code == 200
        assert (await client.get(f"/api/sessions/{sid}")).status_code == 404


@pytest.mark.asyncio
async def test_mcp_mount_rejects_missing_or_unknown_token():
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", follow_redirects=True
    ) as client:
        r = await client.post("/mcp", json={"jsonrpc": "2.0", "method": "initialize"})
        assert r.status_code == 401

        r = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "initialize"},
            headers={"X-MiMCP-Session": "not-a-real-token"},
        )
        assert r.status_code == 401


def _anonymous_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


# Every control-plane route except /api/healthz, as (method, path, json body).
_GUARDED_ROUTES = [
    ("POST", "/api/sessions", {}),
    ("GET", "/api/sessions", None),
    ("GET", "/api/sessions/some-id", None),
    ("DELETE", "/api/sessions/some-id", None),
    ("GET", "/api/sessions/some-id/tools", None),
    ("PUT", "/api/sessions/some-id/tools", {"tools": []}),
    ("GET", "/api/sessions/some-id/calls", None),
    ("GET", "/api/sessions/some-id/snapshot", None),
    ("POST", "/api/sessions/some-id/close", {}),
]


@pytest.mark.asyncio
async def test_api_token_guard():
    app = create_app(Settings(api_token="secret"))
    async with _anonymous_client(app) as c:
        # health is unguarded
        assert (await c.get("/api/healthz")).status_code == 200
        # sessions are guarded
        r = await c.get("/api/sessions")
        assert r.status_code == 401
        assert r.headers["www-authenticate"] == "Bearer"
        r = await c.get("/api/sessions", headers={"Authorization": "Bearer secret"})
        assert r.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,body", _GUARDED_ROUTES)
async def test_api_rejects_missing_or_wrong_token_on_every_route(method, path, body):
    app = create_app(Settings(api_token="secret"))
    async with _anonymous_client(app) as c:
        for headers in (
            {},
            {"Authorization": "Bearer wrong"},
            {"Authorization": "secret"},  # no Bearer scheme
            {"Authorization": "Bearer secre"},  # prefix of the real token
        ):
            r = await c.request(method, path, json=body, headers=headers)
            assert r.status_code == 401, (method, path, headers)


@pytest.mark.asyncio
async def test_api_is_closed_by_default_with_a_generated_token():
    # No token configured: create_app must not leave the control plane open.
    app = create_app(Settings())
    assert app.state.api_token_generated is True
    generated = app.state.settings.api_token
    assert len(generated) >= 32
    async with _anonymous_client(app) as c:
        assert (await c.get("/api/sessions")).status_code == 401
        assert (await c.post("/api/sessions", json={})).status_code == 401
        r = await c.get("/api/sessions", headers={"Authorization": f"Bearer {generated}"})
        assert r.status_code == 200


@pytest.mark.asyncio
async def test_generated_api_tokens_differ_per_app():
    tokens = {create_app(Settings()).state.settings.api_token for _ in range(5)}
    assert len(tokens) == 5


@pytest.mark.asyncio
async def test_configured_api_token_is_not_regenerated():
    app = create_app(Settings(api_token="secret"))
    assert app.state.api_token_generated is False
    assert app.state.settings.api_token == "secret"


@pytest.mark.asyncio
async def test_insecure_opt_out_serves_api_without_auth():
    app = create_app(Settings(insecure_no_api_auth=True))
    assert app.state.api_token_generated is False
    async with _anonymous_client(app) as c:
        assert (await c.get("/api/sessions")).status_code == 200


@pytest.mark.asyncio
async def test_api_fails_closed_when_router_is_built_without_a_token():
    from fastapi import FastAPI

    from mimcp.api import create_api_router

    app = create_app(Settings(api_token="secret"))
    bare = FastAPI()
    bare.include_router(
        create_api_router(
            app.state.registry, app.state.upstreams, app.state.mcp, Settings()
        )
    )
    async with _anonymous_client(bare) as c:
        # An empty configured token must not match an empty "Bearer " header.
        assert (await c.get("/api/sessions")).status_code == 401
        r = await c.get("/api/sessions", headers={"Authorization": "Bearer "})
        assert r.status_code == 401


def test_settings_from_env_reads_api_auth_options(monkeypatch):
    monkeypatch.setenv("MIMCP_API_TOKEN", "from-env")
    monkeypatch.setenv("MIMCP_INSECURE_NO_API_AUTH", "1")
    settings = Settings.from_env()
    assert settings.api_token == "from-env"
    assert settings.insecure_no_api_auth is True
    monkeypatch.delenv("MIMCP_INSECURE_NO_API_AUTH")
    assert Settings.from_env().insecure_no_api_auth is False


# --- agent tokens are not exposed by the control plane --------------------


@pytest.mark.asyncio
async def test_agent_token_is_only_returned_at_creation(client):
    async with client:
        created = (await client.post("/api/sessions", json={"name": "a"})).json()
        token = created["agent_token"]
        sid = created["session_id"]
        assert token and token != sid

        listing = await client.get("/api/sessions")
        detail = await client.get(f"/api/sessions/{sid}")
        tools = await client.get(f"/api/sessions/{sid}/tools")
        calls = await client.get(f"/api/sessions/{sid}/calls")
        for r in (listing, detail, tools, calls):
            assert r.status_code == 200
            assert token not in r.text
        assert all("agent_token" not in s and "mcp" not in s for s in listing.json())
        assert "agent_token" not in detail.json()


@pytest.mark.asyncio
async def test_session_id_is_not_accepted_as_an_agent_token():
    app = create_app(Settings(api_token=API_TOKEN))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers=API_HEADERS,
        follow_redirects=True,
    ) as c:
        created = (await c.post("/api/sessions", json={})).json()
        sid = created["session_id"]
        for headers in (
            {"Authorization": f"Bearer {sid}"},
            {"X-MiMCP-Session": sid},
        ):
            r = await c.post(
                "/mcp", json={"jsonrpc": "2.0", "method": "initialize"}, headers=headers
            )
            assert r.status_code == 401

# --- lifecycle, counts, snapshot -----------------------------------------

_TOOL = {
    "name": "echo",
    "input_schema": {"type": "object"},
    "behavior": {"type": "override", "response": {"text": "canned"}},
}


@pytest.mark.asyncio
async def test_session_view_exposes_counts_status_and_lifecycle(client):
    async with client:
        body = (await client.post("/api/sessions", json={})).json()
        assert body["status"] == "pending"
        assert body["ever_connected"] is False and body["active_connections"] == 0
        assert body["lifecycle"] == "open" and body["strict"] is False
        assert body["counts"] == {
            "total": 0,
            "retained": 0,
            "dropped": 0,
            "in_flight": 0,
            "unfinished": 0,
            "refused": 0,
            "complete": True,
        }
        assert body["disconnected_at"] is None and body["closed_at"] is None
        detail = (await client.get(f"/api/sessions/{body['session_id']}")).json()
        assert detail["counts"] == body["counts"]


@pytest.mark.asyncio
async def test_snapshot_of_an_open_session_is_unsealed(client):
    async with client:
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]
        r = await client.get(f"/api/sessions/{sid}/snapshot")
        assert r.status_code == 200
        snap = r.json()
        assert snap["session"]["session_id"] == sid
        assert snap["calls"] == []
        integrity = snap["integrity"]
        assert integrity["sealed"] is False and integrity["drain"] is None
        assert integrity["counts"]["complete"] is True
        assert len(integrity["calls_sha256"]) == 64
        assert integrity["max_recorded_calls"] == 1000
        assert snap["generated_at"] > 0


@pytest.mark.asyncio
async def test_close_returns_the_sealed_snapshot_and_it_stays_readable(client):
    async with client:
        sid = (await client.post("/api/sessions", json={"tools": [_TOOL]})).json()["session_id"]
        r = await client.post(f"/api/sessions/{sid}/close", json={"drain_timeout_s": 0.5})
        assert r.status_code == 200
        snap = r.json()
        assert snap["session"]["lifecycle"] == "closed"
        assert snap["session"]["closed_at"] is not None
        integrity = snap["integrity"]
        assert integrity["sealed"] is True
        assert integrity["drain"]["requested_timeout_s"] == 0.5
        assert integrity["drain"]["drained"] is True and integrity["drain"]["timed_out"] is False

        # Readable until DELETE, byte-identical, and a second close is a no-op.
        assert (await client.get(f"/api/sessions/{sid}/snapshot")).json() == snap
        assert (await client.post(f"/api/sessions/{sid}/close")).json() == snap
        assert (await client.get(f"/api/sessions/{sid}")).json()["lifecycle"] == "closed"
        assert (await client.get(f"/api/sessions/{sid}/calls")).json() == []


@pytest.mark.asyncio
async def test_close_body_is_optional_and_validated(client):
    async with client:
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]
        for bad in ({"drain_timeout_s": -1}, {"drain_timeout_s": 99999}, {"drain_timeout_s": "x"}):
            assert (await client.post(f"/api/sessions/{sid}/close", json=bad)).status_code == 422
        assert (await client.get(f"/api/sessions/{sid}")).json()["lifecycle"] == "open"
        r = await client.post(f"/api/sessions/{sid}/close")  # no body: default drain
        assert r.status_code == 200
        assert r.json()["integrity"]["drain"]["requested_timeout_s"] == 5.0


@pytest.mark.asyncio
async def test_closed_session_refuses_new_mcp_requests_and_config_changes():
    app = create_app(Settings(api_token=API_TOKEN))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers=API_HEADERS,
        follow_redirects=True,
    ) as c:
        created = (await c.post("/api/sessions", json={"tools": [_TOOL]})).json()
        sid, token = created["session_id"], created["agent_token"]
        await c.post(f"/api/sessions/{sid}/close")

        # The token still identifies the session, but it is sealed.
        r = await c.post(
            "/mcp/",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 409
        assert "closed" in r.json()["detail"]
        counts = (await c.get(f"/api/sessions/{sid}")).json()["counts"]
        assert counts["refused"] == 1 and counts["total"] == 0

        r = await c.put(f"/api/sessions/{sid}/tools", json={"tools": []})
        assert r.status_code == 409


@pytest.mark.asyncio
async def test_delete_distinguishes_unknown_from_deleted(client):
    async with client:
        assert (await client.delete("/api/sessions/never-existed")).status_code == 404
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]
        r = await client.delete(f"/api/sessions/{sid}")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "deleted" and body["session_id"] == sid
        assert body["counts"]["total"] == 0
        # Already deleted: 404, never 200 or 5xx.
        assert (await client.delete(f"/api/sessions/{sid}")).status_code == 404
        assert (await client.get(f"/api/sessions/{sid}/snapshot")).status_code == 404
        assert (await client.post(f"/api/sessions/{sid}/close")).status_code == 404


@pytest.mark.asyncio
async def test_concurrent_deletes_yield_one_200_and_one_404(client):
    import asyncio

    async with client:
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]
        a, b = await asyncio.gather(
            client.delete(f"/api/sessions/{sid}"), client.delete(f"/api/sessions/{sid}")
        )
        assert sorted([a.status_code, b.status_code]) == [200, 404]


@pytest.mark.asyncio
async def test_delete_reports_a_failed_upstream_teardown_as_500():
    app = create_app(Settings(api_token=API_TOKEN))

    async def broken(session_id):
        raise RuntimeError("upstream teardown exploded")

    app.state.upstreams.disconnect = broken
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=API_HEADERS
    ) as c:
        sid = (await c.post("/api/sessions", json={})).json()["session_id"]
        r = await c.delete(f"/api/sessions/{sid}")
        assert r.status_code == 500
        assert "deleted" in r.json()["detail"] and "exploded" in r.json()["detail"]
        # The session itself is gone, so a retry is a clean 404.
        assert (await c.delete(f"/api/sessions/{sid}")).status_code == 404


@pytest.mark.asyncio
async def test_strict_is_a_session_setting_changed_by_put(client):
    async with client:
        sid = (await client.post("/api/sessions", json={"strict": True})).json()["session_id"]
        assert (await client.get(f"/api/sessions/{sid}")).json()["strict"] is True
        # PUT without `strict` keeps it; with `strict` replaces it.
        await client.put(f"/api/sessions/{sid}/tools", json={"tools": []})
        assert (await client.get(f"/api/sessions/{sid}")).json()["strict"] is True
        await client.put(f"/api/sessions/{sid}/tools", json={"tools": [], "strict": False})
        assert (await client.get(f"/api/sessions/{sid}")).json()["strict"] is False
