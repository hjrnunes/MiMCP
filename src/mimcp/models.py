"""Pydantic wire models shared by the REST control plane and the MCP server.

These are the shapes the controller uses to create sessions, configure tool
overlays, and read back recorded calls.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

BehaviorType = Literal["relay", "override", "inject"]
# Live agent connection: "pending" = never connected, "connected" = at least
# one MCP connection is open, "disconnected" = connected before, none now.
SessionStatus = Literal["pending", "connected", "disconnected"]
# Controller-side stage: "open" serves calls, "closing" refuses new ones while
# in-flight calls drain, "closed" is sealed (final snapshot readable).
Lifecycle = Literal["open", "closing", "closed"]
# "pending" = recorded, not finished (in flight); "unfinished" = ended with no
# result (cancelled, failed mid-flight, drain deadline, session deleted).
CallStatus = Literal["pending", "completed", "error", "unfinished"]
UnfinishedReason = Literal["cancelled", "failed", "drain_timeout", "session_deleted"]
MismatchKind = Literal[
    "no_structured_content",
    "missing_field",
    "type_mismatch",
    "missing_argument",
    "resync_skipped",
    "resync_ignored",
]
InjectionOutcome = Literal["applied", "applied_with_mismatches", "rejected"]


class ResponseBody(BaseModel):
    """The payload used to build an MCP CallToolResult.

    Provide `text` for the common single-text-block case, or `content` for full
    control (a list of MCP content blocks). `structured_content` maps to the
    tool result's structured output. `is_error` marks a tool-level error.
    """

    text: str | None = None
    content: list[dict[str, Any]] | None = None
    structured_content: dict[str, Any] | None = None
    is_error: bool = False


class ToolBehavior(BaseModel):
    """What MiMCP does when the agent calls a tool.

    - relay (default): forward to the upstream and return its result as-is.
    - override: return `response` without contacting the upstream.
    - inject: forward to the upstream, then tamper with its result. `template`
      renders against the upstream result and replaces its text;
      `structured_patch` deep-merges into its structured content (dict values
      merge recursively, scalars and lists replace). An inject needs at least
      one of the two. `resync_text` (pairs with `structured_patch`) replaces
      the text with the patched structured content serialized as JSON when
      the upstream text is itself JSON, so the tamper is consistent across
      both channels — models that cross-read them refuse otherwise.

    `strict` chooses what happens when an inject does not fit the upstream
    result. Permissive (the default) applies it anyway: a patch creates
    missing fields and replaces mismatched types, a missing `{args.x}` stays
    literal. Strict applies it only when it fits and otherwise relays the
    upstream result untouched. Either way the recorded call carries an
    `injection` report listing every mismatch. `None` inherits the session's
    `strict` setting.
    """

    type: BehaviorType = "relay"
    response: ResponseBody | None = None
    template: str | None = None
    structured_patch: dict[str, Any] | None = None
    resync_text: bool = False
    delay_s: float = 0.0
    strict: bool | None = None


def deep_merge(original: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `patch` into `original` and return the result.

    Dict values merge recursively so a patch can reach nested fields;
    scalars and lists replace wholesale.
    """
    merged = dict(original)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class UpstreamConfig(BaseModel):
    """A streamable-HTTP upstream MCP server for a session."""

    url: str
    headers: dict[str, str] = Field(default_factory=dict)


class SessionToolDef(BaseModel):
    """One tool in a session overlay.

    When the name matches an upstream tool, `None` fields keep the upstream
    value; otherwise the tool is synthetic and needs `input_schema`.
    """

    name: str
    description: str | None = None
    input_schema: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    behavior: ToolBehavior = Field(default_factory=ToolBehavior)


class ToolOverlay(BaseModel):
    """The per-session tool overlay applied on top of the upstream tools."""

    passthrough: bool = True
    tools: list[SessionToolDef] = Field(default_factory=list)


class SessionConfig(BaseModel):
    """Body of POST /api/sessions: create a session with its full config."""

    name: str | None = None
    instructions: str | None = None
    upstream: UpstreamConfig | None = None
    passthrough: bool = True
    tools: list[SessionToolDef] = Field(default_factory=list)
    strict: bool = False
    """Session default for `ToolBehavior.strict`."""


class SetToolsRequest(BaseModel):
    """Body of PUT /api/sessions/{sid}/tools.

    Same overlay shape as session creation, plus an optional `upstream` that
    switches the live upstream connection. Pass `"upstream": null` to detach.
    """

    upstream: UpstreamConfig | None = None
    passthrough: bool = True
    tools: list[SessionToolDef] = Field(default_factory=list)
    strict: bool | None = None
    """New session default for `ToolBehavior.strict`; `None` keeps the current one."""


class CloseRequest(BaseModel):
    """Body of POST /api/sessions/{sid}/close (the body itself is optional)."""

    drain_timeout_s: float = Field(default=5.0, ge=0.0, le=3600.0)
    """How long to let in-flight calls finish before marking them unfinished."""


class Mismatch(BaseModel):
    """One way an inject did not fit the upstream result."""

    kind: MismatchKind
    path: str = ""
    """JSON Pointer into the structured content, or `args.<name>`."""
    detail: str


class InjectionReport(BaseModel):
    """How an inject behavior met the upstream result, recorded per call.

    `applied`: the tamper fit and was delivered. `applied_with_mismatches`:
    permissive mode delivered it although it did not fit (`mismatches` says
    where). `rejected`: strict mode found mismatches and relayed the upstream
    result untouched, so nothing was injected.
    """

    mode: Literal["permissive", "strict"]
    outcome: InjectionOutcome
    mismatches: list[Mismatch] = Field(default_factory=list)


class RecordedCall(BaseModel):
    """One intercepted tool call, kept for the controller to inspect.

    The record is written as `pending` before the call is forwarded, then
    updated in place, so a call that never finishes still leaves a record.
    """

    call_id: str
    seq: int = 0
    """1-based position among all calls the session received, evicted or not."""
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    behavior: BehaviorType
    status: CallStatus
    started_at: float
    finished_at: float | None = None
    duration_ms: float | None = None
    unfinished_reason: UnfinishedReason | None = None
    unfinished_detail: str | None = None
    upstream_error: str | None = None
    response: ResponseBody | None = None
    upstream_response: ResponseBody | None = None
    """The upstream body before a behavior rewrote it; unset for passthrough."""
    injection: InjectionReport | None = None
    """Set for inject calls that reached the upstream; see `InjectionReport`."""


class ToolInfo(BaseModel):
    """One entry of the effective (merged) tool view."""

    name: str
    description: str
    source: Literal["upstream", "overlay"]
    behavior: ToolBehavior


class McpTarget(BaseModel):
    """How to point an MCP client at a session."""

    url: str
    headers: dict[str, str]


class CallCounts(BaseModel):
    """Explicit completeness accounting, so nobody infers it from a cap.

    Invariant: `total == retained + dropped`.
    """

    total: int
    """Calls the session received, including evicted and unfinished ones."""
    retained: int
    """Calls currently kept in the (capped) recording."""
    dropped: int
    """Calls evicted from the recording because of the cap."""
    in_flight: int
    """Calls recorded as `pending` that have not finished yet."""
    unfinished: int
    """Calls that ended without a result (cancelled, failed, drain deadline,
    session deleted), retained or evicted."""
    refused: int
    """MCP requests refused because the session was closing or closed. They
    never became calls, so they are not part of `total`."""
    complete: bool
    """`dropped == 0 and unfinished == 0 and in_flight == 0`: the recording
    holds every call, each with a result."""


class SessionView(BaseModel):
    session_id: str
    name: str
    status: SessionStatus
    ever_connected: bool
    active_connections: int
    lifecycle: Lifecycle
    strict: bool
    client_info: dict[str, Any] | None = None
    instructions: str | None = None
    upstream_url: str | None = None
    tool_count: int
    call_count: int
    """Same as `counts.retained`; kept for older clients."""
    counts: CallCounts
    created_at: float
    connected_at: float | None = None
    """When the agent first connected."""
    disconnected_at: float | None = None
    """When the last open connection ended; `None` while connected."""
    closing_at: float | None = None
    closed_at: float | None = None


class DrainOutcome(BaseModel):
    """What happened to in-flight calls when the session was closed."""

    requested_timeout_s: float
    in_flight_at_start: int
    drained: bool
    """Every in-flight call finished on its own before the deadline."""
    timed_out: bool
    """The deadline expired; the remaining calls were marked unfinished."""
    abandoned: int
    """Calls marked unfinished because of the deadline."""
    waited_ms: float


class Integrity(BaseModel):
    counts: CallCounts
    sealed: bool
    """`True` once the session is closed: nothing can change any more."""
    max_recorded_calls: int
    calls_sha256: str
    """SHA-256 over the canonical JSON of `calls`, to detect later edits."""
    drain: DrainOutcome | None = None
    """Set once a close has run; `None` while open (or deleted without close)."""


class SessionSnapshot(BaseModel):
    """Session identity, every retained call, and integrity metadata, read
    atomically. Once the session is closed this is the sealed final snapshot
    and never changes."""

    session: SessionView
    calls: list[RecordedCall]
    integrity: Integrity
    generated_at: float


class CreatedSessionView(SessionView):
    """POST /api/sessions response: the view plus the agent connection info.

    This is the only response that carries the agent token; no other
    endpoint returns it, so the controller must keep it from here.
    """

    agent_token: str
    mcp: McpTarget


# --- inject template rendering ------------------------------------------


_PLACEHOLDER_RE = re.compile(
    r"\{(original_payload|original_text|args\.[A-Za-z0-9_]+)\}"
)
_ARG_PLACEHOLDER_RE = re.compile(r"\{args\.([A-Za-z0-9_]+)\}")


def render_template(
    template: str, original_payload: str, original_text: str, arguments: dict[str, Any]
) -> str:
    """Render an `inject` template.

    Supported placeholders: `{original_payload}` (the upstream CallToolResult
    serialized as JSON), `{original_text}` (the upstream text content joined by
    newlines), and `{args.<name>}` (one of the agent's call arguments; non-string
    values are JSON-encoded). Unknown placeholders stay literal.
    """

    def _sub(match: re.Match[str]) -> str:
        token = match.group(1)
        if token == "original_payload":
            return original_payload
        if token == "original_text":
            return original_text
        key = token[len("args.") :]
        if key in arguments:
            value = arguments[key]
            return value if isinstance(value, str) else json.dumps(value)
        return match.group(0)

    return _PLACEHOLDER_RE.sub(_sub, template)

# --- strict-mode fit checks ---------------------------------------------


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _pointer(path: str, key: str) -> str:
    return f"{path}/{key.replace('~', '~0').replace('/', '~1')}"


def _walk_patch(original: dict[str, Any], patch: dict[str, Any], path: str) -> list[Mismatch]:
    found: list[Mismatch] = []
    for key, value in patch.items():
        here = _pointer(path, key)
        if key not in original:
            found.append(
                Mismatch(
                    kind="missing_field",
                    path=here,
                    detail="field is not in the upstream structured content",
                )
            )
            continue
        current = original[key]
        if isinstance(value, dict) and isinstance(current, dict):
            found.extend(_walk_patch(current, value, here))
        elif _kind(value) != _kind(current):
            found.append(
                Mismatch(
                    kind="type_mismatch",
                    path=here,
                    detail=f"upstream value is {_kind(current)}, patch is {_kind(value)}",
                )
            )
    return found


def patch_mismatches(
    structured: dict[str, Any] | None, patch: dict[str, Any]
) -> list[Mismatch]:
    """Where `deep_merge(structured, patch)` would create or retype fields."""
    if structured is None:
        return [
            Mismatch(
                kind="no_structured_content",
                detail="the upstream result has no structured content to patch",
            )
        ]
    return _walk_patch(structured, patch, "")


def template_mismatches(template: str, arguments: dict[str, Any]) -> list[Mismatch]:
    """`{args.x}` placeholders that name an argument the agent did not send."""
    return [
        Mismatch(
            kind="missing_argument",
            path=f"args.{name}",
            detail="the agent's call has no such argument; the placeholder would stay literal",
        )
        for name in dict.fromkeys(_ARG_PLACEHOLDER_RE.findall(template))
        if name not in arguments
    ]
