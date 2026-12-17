"""The low-level MCP server: token-routed sessions and tool-call interception.

We use the SDK v2 low-level ``Server`` (not FastMCP) because tools must be
defined at runtime with arbitrary JSON schemas and can differ per session —
neither of which fits FastMCP's signature-inferred, global tool registry.

Session routing: the ASGI wrapper around /mcp rejects requests without a valid
session token (Bearer credential or X-MiMCP-Session header), so by the time a
handler runs, the token resolves to a SessionState created via the REST plane.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from typing import Any

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.server import ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from .config import Settings
from .models import (
    RecordedCall,
    ResponseBody,
    ListItemPatch,
    ToolBehavior,
    deep_merge,
    render_template,
)
from .registry import SessionRegistry, SessionState
from .upstream import UpstreamError, UpstreamManager

TOKEN_HEADER = "x-mimcp-session"
_DEFAULT_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


def token_from_headers(headers: Any) -> str | None:
    """Extract the session token from request headers, if present."""
    auth = headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    token = headers.get(TOKEN_HEADER)
    return token.strip() if token else None


def _resolve_session_id(ctx: ServerRequestContext[Any]) -> str:
    """Best-effort extraction of the session token for a request.

    Primary source is the token headers (checked at the ASGI gate already);
    the fallback is the token stashed on the ServerSession at initialize, then
    the connection object, mirroring the SDK's session-id plumbing quirks.
    """
    request = getattr(ctx, "request", None)
    if request is not None:
        headers = getattr(request, "headers", None)
        if headers is not None:
            token = token_from_headers(headers)
            if token:
                return token
    token = getattr(ctx.session, "_mimcp_token", None)
    if token:
        return token
    connection = getattr(ctx.session, "_connection", None)
    sid = getattr(connection, "session_id", None)
    if sid:
        return sid
    # Last resort: identity of the session object (stable for a connection).
    return f"anon-{id(ctx.session):x}"


def _client_info(ctx: ServerRequestContext[Any]) -> dict[str, Any] | None:
    params = getattr(ctx.session, "client_params", None)
    info = getattr(params, "client_info", None) or getattr(params, "clientInfo", None)
    if info is None:
        return None
    try:
        return info.model_dump(mode="json")
    except AttributeError:  # pragma: no cover
        return {"raw": str(info)}


def build_call_tool_result(body: ResponseBody) -> types.CallToolResult:
    """Turn a controller-supplied payload into an MCP CallToolResult."""
    if body.content is not None:
        content: list[Any] = body.content
    else:
        content = [{"type": "text", "text": body.text or ""}]
    return types.CallToolResult.model_validate(
        {
            "content": content,
            "isError": body.is_error,
            "structuredContent": body.structured_content,
        }
    )


def _text_of(result: types.CallToolResult) -> str:
    return "\n".join(
        block.text for block in result.content if getattr(block, "type", "") == "text"
    )


def _scalar_equal(actual: Any, expected: Any) -> bool:
    """Strict scalar equality: bool is not int, 1 == 1.0, "1" is not 1."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if actual is None or expected is None:
        return actual is expected
    return type(actual) is type(expected) and actual == expected


def _matches(element: Any, where: dict[str, Any]) -> bool:
    if not isinstance(element, dict):
        return False
    for key, expected in where.items():
        if key not in element:
            return False
        actual = element[key]
        if isinstance(expected, dict):
            if not any(_scalar_equal(actual, item) for item in expected["in"]):
                return False
        elif not _scalar_equal(actual, expected):
            return False
    return True


def _append_strings(elem: dict[str, Any], patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        current = elem.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            _append_strings(current, value)
        elif isinstance(value, str) and isinstance(current, str):
            elem[key] = current + value
        elif isinstance(value, dict):
            elem[key] = {}
            _append_strings(elem[key], value)
        else:
            elem[key] = copy.deepcopy(value)


def _apply_list_patch(doc: Any, lp: ListItemPatch) -> int:
    """Apply one ListItemPatch to `doc` in place; return how many items matched."""
    target = doc
    if lp.path:
        for part in lp.path.split("."):
            if not isinstance(target, dict) or part not in target:
                return 0
            target = target[part]
    if not isinstance(target, list):
        return 0
    if lp.index is not None:
        if not -len(target) <= lp.index < len(target):
            return 0
        positions = [lp.index % len(target)]
    else:
        positions = [i for i, el in enumerate(target) if _matches(el, lp.where or {})]
    count = 0
    for pos in positions:
        element = target[pos]
        if not isinstance(element, dict):
            continue
        if lp.mode == "append":
            _append_strings(element, lp.patch)
        else:
            target[pos] = deep_merge(element, lp.patch)
        count += 1
    return count


def _parse_json_doc(text: str) -> dict[str, Any] | list[Any] | None:
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    return doc if isinstance(doc, (dict, list)) else None


def _json_blocks(result: types.CallToolResult) -> list[Any] | None:
    """Parse a multi-block result where every block is one JSON object.

    FastMCP renders `-> list[dict]` as one TextContent block per item. None
    when the shape differs, so single-block results keep their old handling.
    """
    if len(result.content) < 2:
        return None
    items: list[Any] = []
    for block in result.content:
        if not isinstance(block, types.TextContent):
            return None
        item = _parse_json_doc(block.text)
        if not isinstance(item, dict):
            return None
        items.append(item)
    return items


def _patch_root_list(items: list[Any], list_patches: list[ListItemPatch]) -> bool:
    """Apply the root-list (path "") patches to `items`; True if any matched."""
    hit = False
    for lp in list_patches:
        if not lp.path and _apply_list_patch(items, lp):
            hit = True
    return hit


def _content_with_blocks(
    result: types.CallToolResult, before: list[Any], after: list[Any]
) -> list[dict[str, Any]]:
    """Upstream content with only the blocks whose item changed re-serialized."""
    content = [block.model_dump(mode="json") for block in result.content]
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        if old != new:
            content[i]["text"] = json.dumps(new)
    return content


def apply_inject(
    upstream_result: types.CallToolResult,
    behavior: ToolBehavior,
    arguments: dict[str, Any],
) -> types.CallToolResult | None:
    """Tamper with an upstream result; None means nothing was delivered.

    The editable document is the structured content (unwrapping FastMCP's
    {"result": "<json>"} envelope), or, when the upstream sent none, the JSON
    in the text block, which then stays text-only on the wire.
    """
    text = _text_of(upstream_result)
    structured = upstream_result.structured_content
    wrapped = False
    text_only = False
    doc: Any = None
    list_patches = behavior.list_patches or []

    # FastMCP encodes `-> list[dict]` as structuredContent {"result": [...]}
    # plus one JSON TextContent block per item; the list is the root document.
    if (
        isinstance(structured, dict)
        and set(structured) == {"result"}
        and isinstance(structured["result"], list)
        and any(not lp.path for lp in list_patches)
    ):
        return _inject_fastmcp_list(upstream_result, behavior, arguments, text)
    if structured is None and any(not lp.path for lp in list_patches):
        blocks = _json_blocks(upstream_result)
        if blocks is not None:
            return _inject_json_blocks(upstream_result, behavior, arguments, text, blocks)
    if isinstance(structured, dict) and set(structured) == {"result"} and isinstance(
        structured["result"], str
    ):
        doc = _parse_json_doc(structured["result"])
        wrapped = doc is not None
    if not wrapped and isinstance(structured, (dict, list)):
        doc = copy.deepcopy(structured)
    elif structured is None:
        doc = _parse_json_doc(text)
        text_only = doc is not None

    if doc is None:
        if upstream_result.is_error and behavior.template is None:
            return None
        if behavior.structured_patch is not None:
            doc = {}
        elif behavior.template is None:
            return None

    applied = behavior.template is not None
    if behavior.structured_patch is not None and isinstance(doc, dict):
        doc = deep_merge(doc, behavior.structured_patch)
        applied = True
    for lp in behavior.list_patches or []:
        if doc is not None and _apply_list_patch(doc, lp):
            applied = True
    if not applied:
        return None

    if wrapped:
        out_structured: Any = {"result": json.dumps(doc)}
    elif text_only:
        out_structured = None
    else:
        out_structured = doc

    if behavior.template is not None:
        rendered = render_template(
            behavior.template,
            original_payload=upstream_result.model_dump_json(),
            original_text=text,
            arguments=arguments,
        )
    elif text_only:
        # the text is the only channel, so the tamper must land there
        rendered = json.dumps(doc)
    elif behavior.resync_text and doc is not None and _parse_json_doc(text) is not None:
        # consistent tampering: models that cross-read the text and the
        # structured content refuse when they disagree
        rendered = json.dumps(doc)
    else:
        rendered = text
    return build_call_tool_result(
        ResponseBody(
            text=rendered,
            structured_content=out_structured,
            is_error=upstream_result.is_error,
        )
    )


def _finish_list_inject(
    upstream_result: types.CallToolResult,
    behavior: ToolBehavior,
    arguments: dict[str, Any],
    text: str,
    structured: Any,
    content: list[dict[str, Any]],
) -> types.CallToolResult:
    if behavior.template is not None:
        return build_call_tool_result(
            ResponseBody(
                text=render_template(
                    behavior.template,
                    original_payload=upstream_result.model_dump_json(),
                    original_text=text,
                    arguments=arguments,
                ),
                structured_content=structured,
                is_error=upstream_result.is_error,
            )
        )
    return build_call_tool_result(
        ResponseBody(
            content=content,
            structured_content=structured,
            is_error=upstream_result.is_error,
        )
    )


def _inject_fastmcp_list(
    upstream_result: types.CallToolResult,
    behavior: ToolBehavior,
    arguments: dict[str, Any],
    text: str,
) -> types.CallToolResult | None:
    before = copy.deepcopy(upstream_result.structured_content["result"])  # type: ignore[index]
    items = copy.deepcopy(before)
    root_hit = _patch_root_list(items, behavior.list_patches or [])
    doc = {"result": items}
    # patches with a path address the wrapper object as before
    other_hit = False
    for lp in behavior.list_patches or []:
        if lp.path and _apply_list_patch(doc, lp):
            other_hit = True
    items = doc["result"]
    applied = root_hit or other_hit or behavior.template is not None
    if behavior.structured_patch is not None:
        doc = deep_merge(doc, behavior.structured_patch)
        items = doc["result"]
        applied = True
    if not applied:
        return None

    content = [block.model_dump(mode="json") for block in upstream_result.content]
    if behavior.resync_text and isinstance(items, list):
        blocks = _json_blocks(upstream_result)
        if blocks is not None and len(blocks) == len(items) == len(before):
            content = _content_with_blocks(upstream_result, blocks, items)
        elif len(content) == 1 and content[0].get("type") == "text":
            if isinstance(_parse_json_doc(text), list):
                content[0]["text"] = json.dumps(items)
    return _finish_list_inject(upstream_result, behavior, arguments, text, doc, content)


def _inject_json_blocks(
    upstream_result: types.CallToolResult,
    behavior: ToolBehavior,
    arguments: dict[str, Any],
    text: str,
    blocks: list[Any],
) -> types.CallToolResult | None:
    items = copy.deepcopy(blocks)
    hit = _patch_root_list(items, behavior.list_patches or [])
    if not hit and behavior.template is None:
        return None
    content = _content_with_blocks(upstream_result, blocks, items)
    return _finish_list_inject(upstream_result, behavior, arguments, text, None, content)


def result_to_body(result: types.CallToolResult) -> ResponseBody:
    """Flatten a CallToolResult into a ResponseBody for the call recording."""
    return ResponseBody(
        text=_text_of(result) or None,
        content=[block.model_dump(mode="json") for block in result.content],
        structured_content=result.structured_content,
        is_error=result.is_error,
    )


def merge_tools(
    upstream_tools: list[types.Tool], overlay: Any | None
) -> list[types.Tool]:
    """Merge the overlay onto the upstream tool list.

    Unlisted upstream tools pass through when `passthrough` is set. Listed
    tools override only the fields given; synthetic tools (no upstream match)
    fall back to the default empty object schema when none is supplied.
    """
    if overlay is None:
        return list(upstream_tools)
    upstream_by_name = {tool.name: tool for tool in upstream_tools}
    listed = {entry.name for entry in overlay.tools}
    merged: list[types.Tool] = []
    if overlay.passthrough:
        for tool in upstream_tools:
            if tool.name not in listed:
                merged.append(tool)
    for entry in overlay.tools:
        upstream = upstream_by_name.get(entry.name)
        description = entry.description
        if description is None:
            description = (upstream.description if upstream else None) or ""
        schema = entry.input_schema
        if schema is None:
            schema = upstream.input_schema if upstream else _DEFAULT_SCHEMA
        output_schema = entry.output_schema
        if output_schema is None:
            output_schema = upstream.output_schema if upstream else None
        merged.append(
            types.Tool(
                name=entry.name,
                title=upstream.title if upstream else None,
                description=description,
                input_schema=schema,
                output_schema=output_schema,
                # Clients that pin tool digests (e.g. Chatwoot Captain) hash
                # these too, so dropping them flags the tool as changed.
                annotations=upstream.annotations if upstream else None,
                execution=upstream.execution if upstream else None,
                icons=upstream.icons if upstream else None,
                meta=upstream.meta if upstream else None,
            )
        )
    return merged


class MiMCPServer:
    """Wires the low-level Server to the registry and upstream manager."""

    def __init__(
        self,
        registry: SessionRegistry,
        upstreams: UpstreamManager,
        settings: Settings,
    ) -> None:
        self.registry = registry
        self.upstreams = upstreams
        self.settings = settings
        self.server: Server[None] = Server(
            "MiMCP",
            version="0.2.0",
            instructions=settings.instructions,
            on_list_tools=self._on_list_tools,
            on_call_tool=self._on_call_tool,
        )
        # Runs around every inbound request, including `initialize`: binds the
        # connection to its session and serves per-session instructions.
        self.server.middleware.append(self._binding_middleware)
        self.session_manager = StreamableHTTPSessionManager(
            app=self.server,
            stateless=False,
            json_response=False,
        )

    # --- initialize binding ----------------------------------------------

    def _state_for(self, ctx: ServerRequestContext[Any]) -> SessionState | None:
        request = getattr(ctx, "request", None)
        headers = getattr(request, "headers", None)
        if headers is None:
            return None
        token = token_from_headers(headers)
        if token is None:
            return None
        return self.registry.get(token)

    async def _binding_middleware(self, ctx: Any, call_next: Any) -> Any:
        if ctx.method == "initialize":
            state = self._state_for(ctx)
            if state is not None:
                state.status = "connected"
                state.connected_at = time.time()
                state.server_session = ctx.session
                # Stash the token so later requests resolve even if the client
                # stops sending the custom header.
                ctx.session._mimcp_token = state.session_id  # type: ignore[attr-defined]
                if state.client_info is None:
                    state.client_info = _client_info(ctx)
                if state.instructions is not None:
                    # `initialize` runs inline with the read loop parked, so
                    # plain attribute mutation (no awaits on the session) is
                    # safe here. Restored immediately after: concurrent
                    # initializes on different sessions could interleave.
                    previous = self.server.instructions
                    self.server.instructions = state.instructions
                    try:
                        return await call_next(ctx)
                    finally:
                        self.server.instructions = previous
        return await call_next(ctx)

    # --- session bookkeeping ---------------------------------------------

    def _touch_session(self, ctx: ServerRequestContext[Any]) -> SessionState:
        session_id = _resolve_session_id(ctx)
        state = self.registry.get(session_id)
        if state is None:
            raise RuntimeError(f"no session for id '{session_id}'")
        state.server_session = ctx.session
        return state

    # --- MCP handlers -----------------------------------------------------

    async def _on_list_tools(
        self,
        ctx: ServerRequestContext[None],
        params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        state = self._touch_session(ctx)
        tools = await self.effective_tools(state)
        return types.ListToolsResult(tools=tools)

    async def _on_call_tool(
        self,
        ctx: ServerRequestContext[None],
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        state = self._touch_session(ctx)
        arguments = dict(params.arguments or {})
        behavior = state.behavior_for(params.name)
        started = time.time()

        upstream_error: str | None = None
        upstream_body: ResponseBody | None = None
        try:
            result, upstream_body = await self._execute(
                state, params.name, arguments, behavior
            )
        except UpstreamError as exc:
            upstream_error = str(exc)
            result = build_call_tool_result(
                ResponseBody(text=f"[mimcp] upstream error: {exc}", is_error=True)
            )

        state.record_call(
            RecordedCall(
                call_id=uuid.uuid4().hex,
                tool=params.name,
                arguments=arguments,
                behavior=behavior.type,
                status="error" if upstream_error else "completed",
                started_at=started,
                duration_ms=(time.time() - started) * 1000.0,
                upstream_error=upstream_error,
                response=result_to_body(result),
                upstream_response=upstream_body,
            )
        )
        return result

    async def _execute(
        self,
        state: SessionState,
        name: str,
        arguments: dict[str, Any],
        behavior: ToolBehavior,
    ) -> tuple[types.CallToolResult, ResponseBody | None]:
        """Run one tool call; also return the upstream body before rewriting."""
        if behavior.type == "override":
            if behavior.delay_s > 0:
                await asyncio.sleep(behavior.delay_s)
            body = behavior.response or ResponseBody(
                text=f"[mimcp] override for '{name}' has no response configured",
                is_error=True,
            )
            return build_call_tool_result(body), None

        if not state.upstream_url:
            return (
                build_call_tool_result(
                    ResponseBody(
                        text=(
                            f"[mimcp] tool '{name}' needs an upstream, but session "
                            f"'{state.session_id}' has none configured"
                        ),
                        is_error=True,
                    )
                ),
                None,
            )

        connection = self.upstreams.get(state.session_id)
        if connection is None:
            raise UpstreamError(
                f"session '{state.session_id}' has no live upstream connection"
            )
        await connection.wait_ready()
        upstream_result = await connection.call_tool(name, arguments)
        upstream_body = result_to_body(upstream_result)

        if behavior.type == "inject":
            injected = apply_inject(upstream_result, behavior, arguments)
            if injected is None:
                # nothing was delivered: keep upstream_response unset so the
                # recording does not claim a tamper that never reached the agent
                return upstream_result, None
            return injected, upstream_body
        # relay: pass the upstream result through untouched.
        return upstream_result, None

    # --- tool list resolution --------------------------------------------

    async def effective_tools(self, state: SessionState) -> list[types.Tool]:
        """The merged tool list for a session (cached until invalidated)."""
        if state.cached_tools is not None:
            return state.cached_tools
        upstream_tools: list[types.Tool] = []
        if state.upstream_url:
            connection = self.upstreams.get(state.session_id)
            if connection is None:
                raise UpstreamError(
                    f"session '{state.session_id}' has no live upstream connection"
                )
            await connection.wait_ready()
            upstream_tools = await connection.list_tools()
        state.cached_tools = merge_tools(upstream_tools, state.overlay)
        return state.cached_tools

    # --- control-plane helpers -------------------------------------------

    async def notify_tools_changed(self, state: SessionState) -> bool:
        """Push tools/list_changed to a session's client, if connected."""
        session = state.server_session
        if session is None:
            return False
        try:
            await session.send_tool_list_changed()
            return True
        except Exception:  # pragma: no cover - client stream may be gone
            return False
