"""In-memory session registry: token-keyed session states.

Every session is created via the REST control plane before any agent
connects. A session has two identifiers: `session_id`, a readable handle used
in control-plane URLs and listings, and `agent_token`, a random secret the
agent presents (Bearer credential or X-MiMCP-Session header) on every MCP
request. The token is never derived from, or equal to, the session id.

The session also owns the evidence the controller reads back: every tool call
is recorded as `pending` before it is forwarded and updated in place, the
recording is capped with explicit counts for what the cap evicted, and
`close()` drains in-flight calls and seals a final snapshot.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import secrets
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import anyio
import mcp.types as types

from .models import (
    BehaviorType,
    CallCounts,
    DrainOutcome,
    InjectionReport,
    Integrity,
    Lifecycle,
    RecordedCall,
    ResponseBody,
    SessionConfig,
    SessionSnapshot,
    SessionStatus,
    SessionView,
    ToolBehavior,
    ToolOverlay,
    UnfinishedReason,
)
from .names import name_for_index

if TYPE_CHECKING:
    from mcp.server.session import ServerSession

_DEFAULT_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}

# 32 random bytes = 256 bits of entropy in the agent token.
AGENT_TOKEN_BYTES = 32


@dataclass
class _InFlight:
    """A recorded call that has not finished, plus a handle to cancel it."""

    call: RecordedCall
    scope: anyio.CancelScope | None = None


@dataclass
class SessionState:
    """Everything we track about one session (controller + agent side)."""

    session_id: str
    name: str
    agent_token: str = field(default="", repr=False)
    instructions: str | None = None
    client_info: dict[str, Any] | None = None
    upstream_url: str | None = None
    upstream_headers: dict[str, str] = field(default_factory=dict)
    overlay: ToolOverlay | None = None
    strict: bool = False
    max_recorded_calls: int = 1000
    recorded_calls: deque[RecordedCall] = field(default_factory=deque)
    # Merged tool list served to the agent; invalidated on overlay/upstream
    # changes and rebuilt from the upstream on the next tools/list.
    cached_tools: list[types.Tool] | None = None
    # Reference to the live ServerSession, used to push tools/list_changed.
    server_session: "ServerSession | None" = None
    created_at: float = field(default_factory=time.time)

    # connection state
    ever_connected: bool = False
    active_connections: int = 0
    connected_at: float | None = None
    disconnected_at: float | None = None

    # lifecycle
    lifecycle: Lifecycle = "open"
    closing_at: float | None = None
    closed_at: float | None = None
    drain: DrainOutcome | None = None
    sealed_snapshot: SessionSnapshot | None = None

    # recording accounting (see CallCounts)
    _seq: int = 0
    _dropped: int = 0
    _unfinished: int = 0
    _refused: int = 0
    _inflight: dict[str, _InFlight] = field(default_factory=dict)
    _idle: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self._idle.set()

    # --- overlay ------------------------------------------------------------

    def behavior_for(self, tool: str) -> ToolBehavior:
        """The configured behavior for a tool (relay when not overlaid)."""
        if self.overlay is not None:
            for entry in self.overlay.tools:
                if entry.name == tool:
                    return entry.behavior
        return ToolBehavior()

    def is_overlaid(self, tool: str) -> bool:
        return self.overlay is not None and any(
            entry.name == tool for entry in self.overlay.tools
        )

    def strict_for(self, behavior: ToolBehavior) -> bool:
        return self.strict if behavior.strict is None else behavior.strict

    # --- connection ---------------------------------------------------------

    @property
    def status(self) -> SessionStatus:
        """The agent's live connection state, not just "initialized once"."""
        if not self.ever_connected:
            return "pending"
        return "connected" if self.active_connections > 0 else "disconnected"

    def connection_opened(self) -> None:
        self.ever_connected = True
        self.active_connections += 1
        self.disconnected_at = None
        if self.connected_at is None:
            self.connected_at = time.time()

    def connection_closed(self) -> None:
        if self.active_connections == 0:
            return
        self.active_connections -= 1
        if self.active_connections == 0:
            self.disconnected_at = time.time()

    # --- recording ----------------------------------------------------------

    def begin_call(
        self, tool: str, arguments: dict[str, Any], behavior: BehaviorType
    ) -> RecordedCall:
        """Record a call as `pending`. Call this BEFORE forwarding it anywhere."""
        self._seq += 1
        call = RecordedCall(
            call_id=uuid.uuid4().hex,
            seq=self._seq,
            tool=tool,
            arguments=arguments,
            behavior=behavior,
            status="pending",
            started_at=time.time(),
        )
        if self.max_recorded_calls <= 0:
            self._dropped += 1
        else:
            if len(self.recorded_calls) >= self.max_recorded_calls:
                self.recorded_calls.popleft()
                self._dropped += 1
            self.recorded_calls.append(call)
        # Tracked apart from the buffer: an evicted call can still be in
        # flight, and a drain has to wait for it.
        self._inflight[call.call_id] = _InFlight(call)
        self._idle.clear()
        return call

    def attach_scope(self, call: RecordedCall, scope: anyio.CancelScope) -> None:
        entry = self._inflight.get(call.call_id)
        if entry is not None:
            entry.scope = scope

    def finish_call(
        self,
        call: RecordedCall,
        *,
        response: ResponseBody | None,
        upstream_response: ResponseBody | None = None,
        upstream_error: str | None = None,
        injection: InjectionReport | None = None,
    ) -> bool:
        """Complete a pending call. A call already sealed as unfinished stays so."""
        if call.status != "pending":
            return False
        call.status = "error" if upstream_error else "completed"
        call.response = response
        call.upstream_response = upstream_response
        call.upstream_error = upstream_error
        call.injection = injection
        self._settle(call)
        return True

    def abandon_call(
        self, call: RecordedCall, reason: UnfinishedReason, detail: str | None = None
    ) -> bool:
        """End a pending call with no result, keeping its record."""
        if call.status != "pending":
            return False
        call.status = "unfinished"
        call.unfinished_reason = reason
        call.unfinished_detail = detail
        self._unfinished += 1
        self._settle(call)
        return True

    def _settle(self, call: RecordedCall) -> None:
        call.finished_at = time.time()
        call.duration_ms = (call.finished_at - call.started_at) * 1000.0
        self._inflight.pop(call.call_id, None)
        if not self._inflight:
            self._idle.set()

    def note_refused(self) -> None:
        self._refused += 1

    def counts(self) -> CallCounts:
        retained = len(self.recorded_calls)
        in_flight = len(self._inflight)
        return CallCounts(
            total=self._seq,
            retained=retained,
            dropped=self._dropped,
            in_flight=in_flight,
            unfinished=self._unfinished,
            refused=self._refused,
            complete=self._dropped == 0 and self._unfinished == 0 and in_flight == 0,
        )

    # --- staged close -------------------------------------------------------

    async def close(self, drain_timeout_s: float) -> SessionSnapshot:
        """Stop accepting calls, drain in-flight ones, and seal the snapshot.

        Idempotent: a closed session returns its sealed snapshot unchanged.
        Calls still in flight at the deadline are marked unfinished and their
        handlers are cancelled.
        """
        if self.sealed_snapshot is not None:
            return self.sealed_snapshot
        started = time.monotonic()
        if self.lifecycle == "open":
            self.lifecycle = "closing"
            self.closing_at = time.time()
            self.drain = DrainOutcome(
                requested_timeout_s=drain_timeout_s,
                in_flight_at_start=len(self._inflight),
                drained=False,
                timed_out=False,
                abandoned=0,
                waited_ms=0.0,
            )
        try:
            await asyncio.wait_for(self._idle.wait(), drain_timeout_s)
        except asyncio.TimeoutError:
            pass
        # No awaits from here to the seal: another closer cannot interleave.
        if self.sealed_snapshot is not None:
            return self.sealed_snapshot
        assert self.drain is not None
        abandoned = self._abandon_all("drain_timeout", "session closed before the call finished")
        self.drain.abandoned = abandoned
        self.drain.timed_out = abandoned > 0
        self.drain.drained = abandoned == 0
        self.drain.waited_ms = (time.monotonic() - started) * 1000.0
        return self._seal()

    def force_close(self) -> None:
        """Delete path: end every in-flight call as unfinished and mark closed."""
        self._abandon_all("session_deleted", "session deleted while the call was in flight")
        if self.lifecycle != "closed":
            self.closed_at = time.time()
            self.lifecycle = "closed"

    def _abandon_all(self, reason: UnfinishedReason, detail: str) -> int:
        entries = list(self._inflight.values())
        for entry in entries:
            self.abandon_call(entry.call, reason, detail)
            if entry.scope is not None:
                entry.scope.cancel()
        return len(entries)

    def _seal(self) -> SessionSnapshot:
        self.closed_at = time.time()
        self.lifecycle = "closed"
        self.sealed_snapshot = self.snapshot()
        return self.sealed_snapshot

    # --- views --------------------------------------------------------------

    def snapshot(self) -> SessionSnapshot:
        """Identity, calls and integrity metadata, read atomically."""
        if self.sealed_snapshot is not None:
            return self.sealed_snapshot
        calls = [call.model_copy(deep=True) for call in self.recorded_calls]
        canonical = json.dumps(
            [call.model_dump(mode="json") for call in calls],
            sort_keys=True,
            separators=(",", ":"),
        )
        return SessionSnapshot(
            session=SessionView(**self.view()),
            calls=calls,
            integrity=Integrity(
                counts=self.counts(),
                sealed=self.lifecycle == "closed",
                max_recorded_calls=self.max_recorded_calls,
                calls_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
                drain=self.drain,
            ),
            generated_at=time.time(),
        )

    def view(self, *, tool_count: int | None = None) -> dict[str, Any]:
        counts = self.counts()
        return SessionView(
            session_id=self.session_id,
            name=self.name,
            status=self.status,
            ever_connected=self.ever_connected,
            active_connections=self.active_connections,
            lifecycle=self.lifecycle,
            strict=self.strict,
            client_info=self.client_info,
            instructions=self.instructions,
            upstream_url=self.upstream_url,
            tool_count=(
                len(self.cached_tools) if self.cached_tools is not None else tool_count or 0
            ),
            call_count=counts.retained,
            counts=counts,
            created_at=self.created_at,
            connected_at=self.connected_at,
            disconnected_at=self.disconnected_at,
            closing_at=self.closing_at,
            closed_at=self.closed_at,
        ).model_dump()


class SessionRegistry:
    """Holds all sessions; each has a readable id and a random agent token."""

    def __init__(self, max_recorded_calls: int = 1000) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._max_recorded_calls = max_recorded_calls
        # Monotonic counter driving human-readable session names.
        self._name_counter = 0

    def create(self, config: SessionConfig) -> SessionState:
        """Create a session from a REST config; returns the pending state."""
        self._name_counter += 1
        session_id = self._new_session_id()
        has_overlay = bool(config.tools) or not config.passthrough
        state = SessionState(
            session_id=session_id,
            name=config.name or session_id,
            agent_token=secrets.token_urlsafe(AGENT_TOKEN_BYTES),
            instructions=config.instructions,
            upstream_url=config.upstream.url if config.upstream else None,
            upstream_headers=dict(config.upstream.headers) if config.upstream else {},
            overlay=(
                ToolOverlay(passthrough=config.passthrough, tools=list(config.tools))
                if has_overlay
                else None
            ),
            strict=config.strict,
            max_recorded_calls=self._max_recorded_calls,
        )
        self._sessions[session_id] = state
        return state

    def _new_session_id(self) -> str:
        while True:
            session_id = f"{name_for_index(self._name_counter - 1)}-{uuid.uuid4().hex[:4]}"
            if session_id not in self._sessions:
                return session_id

    def get(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def get_by_token(self, token: str | None) -> SessionState | None:
        """Resolve an agent token to its session, comparing in constant time.

        Scans every session without an early exit so timing does not reveal
        how much of a guessed token matched.
        """
        if not token:
            return None
        presented = token.encode()
        match: SessionState | None = None
        for state in self._sessions.values():
            if hmac.compare_digest(state.agent_token.encode(), presented):
                match = state
        return match

    def remove(self, session_id: str) -> SessionState | None:
        return self._sessions.pop(session_id, None)

    def list(self) -> list[SessionState]:
        return list(self._sessions.values())
