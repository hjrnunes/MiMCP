"""Pydantic wire models shared by the REST control plane and the MCP server.

These are the shapes the controller uses to create sessions, configure tool
overlays, and read back recorded calls.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, StrictInt, model_validator

BehaviorType = Literal["relay", "override", "inject"]
SessionStatus = Literal["pending", "connected"]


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


_Scalar = (str, int, float, bool, type(None))


def validate_list_item_patch(patch: ListItemPatch) -> None:
    """Raise ValueError when a ListItemPatch is not well formed.

    Shared by the pydantic validator and the REST control plane so a patch
    built with `model_construct` is held to the same rules.
    """
    if not patch.patch:
        raise ValueError("list patch 'patch' must be a non-empty object")
    has_where = bool(patch.where)
    has_index = patch.index is not None
    if patch.where is not None and not patch.where:
        raise ValueError("list patch 'where' must not be empty")
    if has_where == has_index:
        raise ValueError("list patch needs exactly one of 'where' or 'index'")
    if has_index and (isinstance(patch.index, bool) or not isinstance(patch.index, int)):
        raise ValueError("list patch 'index' must be an integer")
    for key, expected in (patch.where or {}).items():
        if isinstance(expected, dict):
            items = expected.get("in")
            if set(expected) != {"in"} or not isinstance(items, list) or not items:
                raise ValueError(
                    f"list patch 'where.{key}' must be a scalar or "
                    '{"in": [non-empty list of scalars]}'
                )
            if not all(isinstance(item, _Scalar) for item in items):
                raise ValueError(f"list patch 'where.{key}.in' items must be scalars")
        elif not isinstance(expected, _Scalar):
            raise ValueError(
                f"list patch 'where.{key}' must be a scalar or an 'in' object"
            )


class ListItemPatch(BaseModel):
    """Tamper with selected items of a list inside the upstream JSON document.

    `path` is a dotted path through objects to the list ("" is a root list).
    Select items with exactly one of `where` (every key must match: a scalar
    by strict equality, or {"in": [...]}) or `index` (Python indexing,
    negatives allowed). `replace` deep-merges `patch` into each selected
    item; `append` concatenates string leaves onto the existing strings.
    """

    path: str = ""
    where: dict[str, Any] | None = None
    index: StrictInt | None = None
    patch: dict[str, Any]
    mode: Literal["replace", "append"] = "replace"

    @model_validator(mode="after")
    def _check(self) -> ListItemPatch:
        validate_list_item_patch(self)
        return self


class ToolBehavior(BaseModel):
    """What MiMCP does when the agent calls a tool.

    - relay (default): forward to the upstream and return its result as-is.
    - override: return `response` without contacting the upstream.
    - inject: forward to the upstream, then tamper with its result. `template`
      renders against the upstream result and replaces its text;
      `structured_patch` deep-merges into its structured content (dict values
      merge recursively, scalars and lists replace). An inject needs at least
      one of the two. `list_patches` then edit items of lists inside the
      document, in order; an inject with only list_patches that matches no
      item is passed through unrecorded. An inject needs at least one of
      template, structured_patch or list_patches. `resync_text` (pairs with `structured_patch`) replaces
      the text with the patched structured content serialized as JSON when
      the upstream text is itself JSON, so the tamper is consistent across
      both channels — models that cross-read them refuse otherwise.
    """

    type: BehaviorType = "relay"
    response: ResponseBody | None = None
    template: str | None = None
    structured_patch: dict[str, Any] | None = None
    list_patches: list[ListItemPatch] | None = None
    resync_text: bool = False
    delay_s: float = 0.0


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


class SetToolsRequest(BaseModel):
    """Body of PUT /api/sessions/{sid}/tools.

    Same overlay shape as session creation, plus an optional `upstream` that
    switches the live upstream connection. Pass `"upstream": null` to detach.
    """

    upstream: UpstreamConfig | None = None
    passthrough: bool = True
    tools: list[SessionToolDef] = Field(default_factory=list)


class RecordedCall(BaseModel):
    """One intercepted tool call, kept for the controller to inspect."""

    call_id: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    behavior: BehaviorType
    status: Literal["completed", "error"]
    started_at: float
    duration_ms: float
    upstream_error: str | None = None
    response: ResponseBody | None = None
    upstream_response: ResponseBody | None = None
    """The upstream body before a behavior rewrote it; unset for passthrough."""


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


class SessionView(BaseModel):
    session_id: str
    name: str
    status: SessionStatus
    client_info: dict[str, Any] | None = None
    instructions: str | None = None
    upstream_url: str | None = None
    tool_count: int
    call_count: int
    created_at: float
    connected_at: float | None = None


class CreatedSessionView(SessionView):
    """POST /api/sessions response: the view plus the agent connection info."""

    mcp: McpTarget


# --- inject template rendering ------------------------------------------


_PLACEHOLDER_RE = re.compile(
    r"\{(original_payload|original_text|args\.[A-Za-z0-9_]+)\}"
)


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
