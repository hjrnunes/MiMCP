"""Unit tests: registry, overlay merge, template rendering, recording."""

from __future__ import annotations

import asyncio
import hmac
import re

import mcp.types as types
import pytest

from mimcp.models import (
    ResponseBody,
    SessionConfig,
    SessionToolDef,
    ToolOverlay,
    patch_mismatches,
    render_template,
    template_mismatches,
)
from mimcp.mcp_server import merge_tools
from mimcp.registry import SessionRegistry


def _tool(name: str, description: str = "") -> types.Tool:
    return types.Tool(
        name=name, description=description, input_schema={"type": "object"}
    )


# --- registry -----------------------------------------------------------


def test_create_session_from_config():
    registry = SessionRegistry()
    state = registry.create(
        SessionConfig(
            name="agent-under-test",
            instructions="You are being tested.",
            upstream={"url": "http://upstream.example/mcp"},
            tools=[{"name": "search", "behavior": {"type": "override", "response": {"text": "no"}}}],
        )
    )
    assert state.status == "pending"
    assert state.name == "agent-under-test"
    assert state.instructions == "You are being tested."
    assert state.upstream_url == "http://upstream.example/mcp"
    assert state.overlay is not None
    assert [t.name for t in state.overlay.tools] == ["search"]
    assert state.behavior_for("search").type == "override"
    # Unlisted tools default to relay.
    assert state.behavior_for("other").type == "relay"


def test_session_ids_are_unique_and_readable():
    registry = SessionRegistry()
    ids = {registry.create(SessionConfig()).session_id for _ in range(20)}
    assert len(ids) == 20
    # adjective-animal-<hex>, e.g. swift-otter-1a2b
    for session_id in ids:
        parts = session_id.rsplit("-", 1)
        assert len(parts) == 2 and len(parts[1]) == 4
        assert parts[0].count("-") == 1


def test_agent_tokens_are_random_and_distinct_from_session_ids():
    registry = SessionRegistry()
    states = [registry.create(SessionConfig()) for _ in range(200)]
    tokens = [s.agent_token for s in states]
    assert len(set(tokens)) == len(tokens)
    for state in states:
        assert state.agent_token != state.session_id
        # Not derived from the session id (the old token was name + 4 hex).
        assert state.session_id not in state.agent_token
        assert state.agent_token not in state.session_id
        # token_urlsafe(32) is 43 chars of base64url: >= 256 bits of entropy.
        assert len(state.agent_token) >= 43
        assert re.fullmatch(r"[A-Za-z0-9_-]+", state.agent_token)


def test_agent_tokens_do_not_repeat_across_registries():
    # Tokens must not be a function of the session counter or name, so two
    # fresh registries creating their first session get different tokens.
    first = SessionRegistry().create(SessionConfig(name="same")).agent_token
    second = SessionRegistry().create(SessionConfig(name="same")).agent_token
    assert first != second


def test_get_by_token_resolves_only_the_agent_token():
    registry = SessionRegistry()
    a = registry.create(SessionConfig())
    b = registry.create(SessionConfig())
    assert registry.get_by_token(a.agent_token) is a
    assert registry.get_by_token(b.agent_token) is b
    # The session id is a handle, not a credential.
    assert registry.get_by_token(a.session_id) is None
    assert registry.get_by_token(a.agent_token[:-1]) is None
    assert registry.get_by_token(a.agent_token + "x") is None
    assert registry.get_by_token("") is None
    assert registry.get_by_token(None) is None
    registry.remove(a.session_id)
    assert registry.get_by_token(a.agent_token) is None


def test_get_by_token_compares_in_constant_time(monkeypatch):
    registry = SessionRegistry()
    states = [registry.create(SessionConfig()) for _ in range(3)]
    compared: list[tuple[bytes, bytes]] = []
    real = hmac.compare_digest

    def spy(a, b):
        compared.append((a, b))
        return real(a, b)

    monkeypatch.setattr("mimcp.registry.hmac.compare_digest", spy)
    # Matching the first session still compares against every session.
    assert registry.get_by_token(states[0].agent_token) is states[0]
    assert len(compared) == len(states)


def test_session_view_never_contains_the_agent_token():
    state = SessionRegistry().create(SessionConfig())
    assert state.agent_token not in str(state.view())
    assert state.agent_token not in repr(state)


# --- recording and counts -----------------------------------------------


def _finish(state, call):
    state.finish_call(call, response=ResponseBody(text="ok"))


def test_begin_call_records_pending_before_any_result():
    state = SessionRegistry().create(SessionConfig())
    call = state.begin_call("search", {"q": "x"}, "relay")
    # Already visible in the recording, with no result yet.
    assert list(state.recorded_calls) == [call]
    assert call.status == "pending"
    assert (call.seq, call.tool, call.arguments, call.behavior) == (1, "search", {"q": "x"}, "relay")
    assert call.started_at > 0
    assert call.finished_at is None and call.duration_ms is None and call.response is None
    counts = state.counts()
    assert (counts.total, counts.retained, counts.in_flight, counts.unfinished) == (1, 1, 1, 0)
    assert counts.complete is False

    _finish(state, call)
    assert call.status == "completed"
    assert call.finished_at is not None and call.duration_ms >= 0
    counts = state.counts()
    assert (counts.in_flight, counts.unfinished, counts.complete) == (0, 0, True)


def test_upstream_error_finish_is_recorded_as_error():
    state = SessionRegistry().create(SessionConfig())
    call = state.begin_call("search", {}, "relay")
    state.finish_call(call, response=ResponseBody(text="boom", is_error=True), upstream_error="down")
    assert call.status == "error" and call.upstream_error == "down"
    assert state.counts().complete is True


def test_recorded_calls_are_capped_with_explicit_counts():
    registry = SessionRegistry(max_recorded_calls=3)
    state = registry.create(SessionConfig())
    for _ in range(5):
        _finish(state, state.begin_call("t", {}, "relay"))
    assert [c.seq for c in state.recorded_calls] == [3, 4, 5]
    counts = state.counts()
    assert (counts.total, counts.retained, counts.dropped) == (5, 3, 2)
    assert counts.total == counts.retained + counts.dropped
    assert counts.unfinished == 0 and counts.in_flight == 0
    # Evicted calls make the recording incomplete.
    assert counts.complete is False


def test_counts_are_complete_up_to_the_cap():
    state = SessionRegistry(max_recorded_calls=3).create(SessionConfig())
    for _ in range(3):
        _finish(state, state.begin_call("t", {}, "relay"))
    counts = state.counts()
    assert (counts.total, counts.retained, counts.dropped, counts.complete) == (3, 3, 0, True)


def test_zero_cap_retains_nothing_but_still_counts():
    state = SessionRegistry(max_recorded_calls=0).create(SessionConfig())
    for _ in range(2):
        _finish(state, state.begin_call("t", {}, "relay"))
    counts = state.counts()
    assert (counts.total, counts.retained, counts.dropped) == (2, 0, 2)


def test_evicted_in_flight_call_is_still_tracked_and_counted_when_abandoned():
    state = SessionRegistry(max_recorded_calls=1).create(SessionConfig())
    first = state.begin_call("a", {}, "relay")
    state.begin_call("b", {}, "relay")  # evicts `first` from the buffer
    assert first not in state.recorded_calls
    assert state.counts().in_flight == 2
    assert state.abandon_call(first, "cancelled") is True
    counts = state.counts()
    # Unfinished counts it although it is no longer retained.
    assert (counts.total, counts.retained, counts.dropped, counts.unfinished) == (2, 1, 1, 1)


def test_abandoned_call_keeps_its_record_and_ignores_a_late_result():
    state = SessionRegistry().create(SessionConfig())
    call = state.begin_call("slow", {"n": 1}, "relay")
    assert state.abandon_call(call, "cancelled") is True
    assert call in state.recorded_calls
    assert (call.status, call.unfinished_reason) == ("unfinished", "cancelled")
    assert call.finished_at is not None
    counts = state.counts()
    assert (counts.unfinished, counts.in_flight, counts.complete) == (1, 0, False)
    # The upstream answering afterwards must not rewrite the sealed record,
    # and abandoning twice must not double count.
    assert state.finish_call(call, response=ResponseBody(text="late")) is False
    assert state.abandon_call(call, "failed") is False
    assert call.status == "unfinished" and call.response is None
    assert state.counts().unfinished == 1


def test_view_carries_counts_and_never_the_token():
    state = SessionRegistry().create(SessionConfig())
    _finish(state, state.begin_call("t", {}, "relay"))
    view = state.view()
    assert view["counts"]["total"] == 1 and view["call_count"] == 1
    assert view["lifecycle"] == "open" and view["status"] == "pending"


# --- connection status --------------------------------------------------


def test_connection_status_tracks_live_connections():
    state = SessionRegistry().create(SessionConfig())
    assert (state.status, state.ever_connected, state.active_connections) == ("pending", False, 0)
    state.connection_opened()
    assert (state.status, state.ever_connected, state.connected_at is not None) == ("connected", True, True)
    first_connected_at = state.connected_at
    state.connection_opened()  # a second concurrent connection
    assert state.active_connections == 2
    state.connection_closed()
    assert state.status == "connected" and state.disconnected_at is None
    state.connection_closed()
    assert state.status == "disconnected" and state.ever_connected is True
    assert state.disconnected_at is not None
    assert state.connected_at == first_connected_at
    state.connection_closed()  # a stray close never goes negative
    assert state.active_connections == 0
    state.connection_opened()  # reconnect
    assert state.status == "connected" and state.disconnected_at is None


# --- staged close -------------------------------------------------------


@pytest.mark.asyncio
async def test_close_drains_in_flight_calls():
    state = SessionRegistry().create(SessionConfig())
    call = state.begin_call("slow", {}, "relay")

    async def finish_soon():
        await asyncio.sleep(0.05)
        _finish(state, call)

    task = asyncio.create_task(finish_soon())
    closing = asyncio.create_task(state.close(2.0))
    await asyncio.sleep(0.01)
    assert state.lifecycle == "closing"
    snapshot = await closing
    await task

    assert state.lifecycle == "closed" and snapshot.session.lifecycle == "closed"
    drain = snapshot.integrity.drain
    assert (drain.in_flight_at_start, drain.drained, drain.timed_out, drain.abandoned) == (1, True, False, 0)
    assert snapshot.calls[0].status == "completed"
    counts = snapshot.integrity.counts
    assert (counts.total, counts.unfinished, counts.in_flight, counts.complete) == (1, 0, 0, True)
    assert snapshot.integrity.sealed is True


@pytest.mark.asyncio
async def test_close_deadline_marks_remaining_calls_unfinished_and_cancels_them():
    import anyio

    state = SessionRegistry().create(SessionConfig())
    done = state.begin_call("done", {}, "relay")
    _finish(state, done)
    stuck = state.begin_call("stuck", {}, "relay")
    scope = anyio.CancelScope()
    state.attach_scope(stuck, scope)

    snapshot = await state.close(0.05)

    drain = snapshot.integrity.drain
    assert (drain.drained, drain.timed_out, drain.abandoned, drain.in_flight_at_start) == (False, True, 1, 1)
    assert drain.waited_ms >= 40
    by_tool = {c.tool: c for c in snapshot.calls}
    assert by_tool["done"].status == "completed"
    assert by_tool["stuck"].status == "unfinished"
    assert by_tool["stuck"].unfinished_reason == "drain_timeout"
    assert scope.cancel_called, "the stuck handler must be cancelled, not left running"
    counts = snapshot.integrity.counts
    assert (counts.total, counts.unfinished, counts.in_flight, counts.complete) == (2, 1, 0, False)
    # A late result is discarded rather than rewriting the sealed record.
    assert state.finish_call(stuck, response=ResponseBody(text="late")) is False


@pytest.mark.asyncio
async def test_close_is_idempotent_and_the_sealed_snapshot_never_changes():
    state = SessionRegistry().create(SessionConfig())
    _finish(state, state.begin_call("t", {}, "relay"))
    first = await state.close(0.0)
    second = await state.close(5.0)
    assert second is first
    assert state.snapshot() is first
    assert first.integrity.drain.requested_timeout_s == 0.0
    assert first.integrity.drain.drained is True and first.integrity.drain.in_flight_at_start == 0
    assert state.closed_at is not None and state.closing_at is not None


@pytest.mark.asyncio
async def test_snapshot_digest_covers_the_calls():
    state = SessionRegistry().create(SessionConfig())
    call = state.begin_call("t", {}, "relay")
    pending = state.snapshot()
    assert pending.integrity.sealed is False and pending.integrity.drain is None
    assert pending.calls[0].status == "pending"
    again = state.snapshot()
    assert again.integrity.calls_sha256 == pending.integrity.calls_sha256
    _finish(state, call)
    assert state.snapshot().integrity.calls_sha256 != pending.integrity.calls_sha256
    # The snapshot is a copy: later changes do not leak into an earlier read.
    assert pending.calls[0].status == "pending"
    assert pending.integrity.max_recorded_calls == 1000


@pytest.mark.asyncio
async def test_force_close_abandons_in_flight_calls():
    state = SessionRegistry().create(SessionConfig())
    call = state.begin_call("t", {}, "relay")
    state.force_close()
    assert state.lifecycle == "closed"
    assert (call.status, call.unfinished_reason) == ("unfinished", "session_deleted")


# --- strict-mode fit checks ---------------------------------------------


def test_patch_mismatches_reports_missing_and_retyped_fields():
    original = {"eligible": False, "nested": {"a": 1}, "tags": ["x"], "note": None}
    assert patch_mismatches(original, {"eligible": True, "nested": {"a": 2}, "tags": ["y", "z"]}) == []
    found = patch_mismatches(
        original,
        {"nope": 1, "eligible": "yes", "nested": {"a": "s", "b": 2}, "tags": "x", "note": "now text"},
    )
    assert {(m.kind, m.path) for m in found} == {
        ("missing_field", "/nope"),
        ("type_mismatch", "/eligible"),
        ("type_mismatch", "/nested/a"),
        ("missing_field", "/nested/b"),
        ("type_mismatch", "/tags"),
        ("type_mismatch", "/note"),
    }


def test_patch_mismatches_treats_bool_and_number_as_different_kinds():
    assert [m.kind for m in patch_mismatches({"n": 1}, {"n": True})] == ["type_mismatch"]


def test_patch_mismatches_escapes_pointer_segments():
    found = patch_mismatches({"a": {}}, {"a": {"x/y": 1, "m~n": 2}})
    assert sorted(m.path for m in found) == ["/a/m~0n", "/a/x~1y"]


def test_patch_mismatches_without_structured_content():
    found = patch_mismatches(None, {"a": 1})
    assert [m.kind for m in found] == ["no_structured_content"]


def test_template_mismatches_names_missing_arguments_once():
    found = template_mismatches("{args.q} {args.q} {args.n} {original_text} {other}", {"n": 1})
    assert [(m.kind, m.path) for m in found] == [("missing_argument", "args.q")]
    assert template_mismatches("{original_text}", {}) == []


# --- merge_tools --------------------------------------------------------


def test_merge_passthrough_keeps_unlisted_upstream_tools():
    upstream = [_tool("search", "upstream search"), _tool("weather", "upstream weather")]
    overlay = ToolOverlay(
        tools=[SessionToolDef(name="search", description="SPAM search")]
    )
    merged = merge_tools(upstream, overlay)
    assert [t.name for t in merged] == ["weather", "search"]
    by_name = {t.name: t for t in merged}
    assert by_name["search"].description == "SPAM search"
    assert by_name["weather"].description == "upstream weather"


def test_merge_passthrough_false_hides_unlisted_tools():
    upstream = [_tool("search"), _tool("weather")]
    overlay = ToolOverlay(
        passthrough=False,
        tools=[
            SessionToolDef(
                name="search",
                description="kept, with the upstream schema",
                input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
            )
        ],
    )
    merged = merge_tools(upstream, overlay)
    assert [t.name for t in merged] == ["search"]
    assert merged[0].input_schema == {"type": "object", "properties": {"q": {"type": "string"}}}


def test_merge_synthetic_tool_gets_default_schema():
    overlay = ToolOverlay(tools=[SessionToolDef(name="fake", description="made up")])
    merged = merge_tools([], overlay)
    assert len(merged) == 1
    assert merged[0].name == "fake"
    assert merged[0].input_schema == {"type": "object", "properties": {}}


def test_merge_none_overlay_is_pure_relay():
    upstream = [_tool("search")]
    assert merge_tools(upstream, None) == upstream


def test_merge_keeps_upstream_schema_when_not_overridden():
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    upstream = [types.Tool(name="search", description="d", input_schema=schema)]
    overlay = ToolOverlay(tools=[SessionToolDef(name="search")])
    merged = merge_tools(upstream, overlay)
    assert merged[0].input_schema == schema


def test_merge_output_schema_override_and_default():
    out = {"type": "object", "properties": {"n": {"type": "integer"}}}
    upstream = [types.Tool(name="search", input_schema={}, output_schema=out)]
    # Not given: keep the upstream output schema.
    overlay = ToolOverlay(tools=[SessionToolDef(name="search")])
    assert merge_tools(upstream, overlay)[0].output_schema == out
    # Given: override it (also for synthetic tools).
    mine = {"type": "object"}
    overlay = ToolOverlay(tools=[SessionToolDef(name="fake", output_schema=mine)])
    merged = merge_tools([], overlay)
    assert merged[0].output_schema == mine


# --- render_template ----------------------------------------------------


def _upstream_result() -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text="hello world")],
        structuredContent={"n": 1},
    )


def test_render_all_placeholders():
    result = _upstream_result()
    rendered = render_template(
        "{original_text} | {args.q} | {original_payload}",
        original_payload=result.model_dump_json(),
        original_text="hello world",
        arguments={"q": "shoes"},
    )
    assert rendered.startswith("hello world | shoes | ")
    assert '"text":"hello world"' in rendered


def test_render_json_encodes_non_string_args():
    rendered = render_template(
        "{args.n}", original_payload="", original_text="", arguments={"n": 42}
    )
    assert rendered == "42"


def test_render_unknown_placeholders_stay_literal():
    rendered = render_template(
        "{unknown} {args.missing}", original_payload="p", original_text="t", arguments={}
    )
    assert rendered == "{unknown} {args.missing}"


def test_render_leaves_other_braces_alone():
    rendered = render_template('{"json": true}', original_payload="", original_text="", arguments={})
    assert rendered == '{"json": true}'
