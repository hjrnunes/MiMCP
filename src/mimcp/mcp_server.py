"""The low-level MCP server: token-routed sessions and tool-call interception.

We use the SDK v2 low-level ``Server`` (not FastMCP) because tools must be
defined at runtime with arbitrary JSON schemas and can differ per session —
neither of which fits FastMCP's signature-inferred, global tool registry.

Session routing: the ASGI wrapper around /mcp rejects requests without a valid
agent token (Bearer credential or X-MiMCP-Session header), so by the time a
handler runs, the token resolves to a SessionState created via the REST plane.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.server import ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from .config import Settings
from .models import (
    InjectionReport,
    Mismatch,
    ResponseBody,
    ToolBehavior,
    deep_merge,
    patch_mismatches,
    render_template,
    template_mismatches,
)
from .registry import SessionRegistry, SessionState
from .upstream import UpstreamError, UpstreamManager

TOKEN_HEADER = "x-mimcp-session"
_DEFAULT_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


def token_from_headers(headers: Any) -> str | None:
    """Extract the agent token from request headers, if present."""
    auth = headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    token = headers.get(TOKEN_HEADER)
    return token.strip() if token else None


def _resolve_token(ctx: ServerRequestContext[Any]) -> str:
    """Best-effort extraction of the agent token for a request.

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
            session_idle_timeout=settings.mcp_idle_timeout_s,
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
        return self.registry.get_by_token(token)

    @staticmethod
    def _track_connection(state: SessionState, session: Any) -> None:
        """Count the agent connection and notice when it goes away.

        The SDK unwinds a per-connection exit stack when the transport session
        ends (client DELETE, idle timeout, crash), which is the only signal
        for a real disconnect.
        """
        if getattr(session, "_mimcp_counted", False):
            return
        session._mimcp_counted = True
        state.connection_opened()
        stack = getattr(getattr(session, "_connection", None), "exit_stack", None)
        if stack is not None:
            stack.callback(state.connection_closed)

    async def _binding_middleware(self, ctx: Any, call_next: Any) -> Any:
        if ctx.method == "initialize":
            state = self._state_for(ctx)
            if state is not None:
                self._track_connection(state, ctx.session)
                state.server_session = ctx.session
                # Stash the token so later requests resolve even if the client
                # stops sending the custom header.
                ctx.session._mimcp_token = state.agent_token  # type: ignore[attr-defined]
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
        state = self.registry.get_by_token(_resolve_token(ctx))
        if state is None:
            raise RuntimeError("no session for the presented token")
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
        if state.lifecycle != "open":
            # Normally the /mcp gate refuses these first; this covers a request
            # that was already past the gate when the close began.
            state.note_refused()
            return build_call_tool_result(
                ResponseBody(
                    text=f"[mimcp] session is {state.lifecycle}; call refused",
                    is_error=True,
                )
            )
        arguments = dict(params.arguments or {})
        behavior = state.behavior_for(params.name)

        # Record before forwarding: whatever happens next, the call has a
        # record, and a cancellation can never escape without one.
        call = state.begin_call(params.name, arguments, behavior.type)
        with anyio.CancelScope() as scope:
            state.attach_scope(call, scope)
            try:
                result, upstream_body, injection = await self._execute(
                    state, params.name, arguments, behavior
                )
                state.finish_call(
                    call,
                    response=result_to_body(result),
                    upstream_response=upstream_body,
                    injection=injection,
                )
            except UpstreamError as exc:
                result = build_call_tool_result(
                    ResponseBody(text=f"[mimcp] upstream error: {exc}", is_error=True)
                )
                state.finish_call(
                    call, response=result_to_body(result), upstream_error=str(exc)
                )
            except BaseException as exc:
                # Cancelled (client went away, close deadline) or crashed
                # mid-flight: keep the record, as unfinished.
                cancelled = isinstance(exc, asyncio.CancelledError)
                state.abandon_call(
                    call,
                    "cancelled" if cancelled else "failed",
                    None if cancelled else f"{type(exc).__name__}: {exc}",
                )
                raise
        if scope.cancelled_caught:
            return build_call_tool_result(
                ResponseBody(
                    text="[mimcp] session closed before the call finished", is_error=True
                )
            )
        return result

    async def _execute(
        self,
        state: SessionState,
        name: str,
        arguments: dict[str, Any],
        behavior: ToolBehavior,
    ) -> tuple[types.CallToolResult, ResponseBody | None, InjectionReport | None]:
        """Run one tool call.

        Also returns the upstream body before rewriting and, for an inject,
        how it fit the upstream result.
        """
        if behavior.type == "override":
            if behavior.delay_s > 0:
                await asyncio.sleep(behavior.delay_s)
            body = behavior.response or ResponseBody(
                text=f"[mimcp] override for '{name}' has no response configured",
                is_error=True,
            )
            return build_call_tool_result(body), None, None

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
            return self._inject(state, behavior, upstream_result, upstream_body, arguments)
        # relay: pass the upstream result through untouched.
        return upstream_result, None, None

    def _inject(
        self,
        state: SessionState,
        behavior: ToolBehavior,
        upstream_result: types.CallToolResult,
        upstream_body: ResponseBody,
        arguments: dict[str, Any],
    ) -> tuple[types.CallToolResult, ResponseBody | None, InjectionReport]:
        """Tamper with an upstream result and report how well it fit.

        Permissive mode applies the tamper regardless, as it always has;
        strict mode relays the upstream result untouched when anything does
        not fit. Both list the mismatches in the report.
        """
        strict = state.strict_for(behavior)
        mismatches: list[Mismatch] = []

        # Keep the upstream structured content: clients that enforce a
        # tool's output schema reject text-only results (OGX does). A
        # structured_patch deep-merges surgical tampering into it.
        structured = upstream_result.structured_content
        if behavior.structured_patch is not None:
            mismatches += patch_mismatches(structured, behavior.structured_patch)
            structured = deep_merge(structured or {}, behavior.structured_patch)
        text = _text_of(upstream_result)
        if behavior.template is not None:
            mismatches += template_mismatches(behavior.template, arguments)
            if behavior.resync_text:
                mismatches.append(
                    Mismatch(
                        kind="resync_ignored",
                        detail="resync_text has no effect when a template is set",
                    )
                )
            rendered = render_template(
                behavior.template,
                original_payload=upstream_result.model_dump_json(),
                original_text=text,
                arguments=arguments,
            )
        elif behavior.resync_text:
            # consistent tampering: models that cross-read the text and
            # the structured content refuse when they disagree, so hand
            # them the patched object as JSON when the text was JSON too
            rendered = text
            if structured is None:
                mismatches.append(
                    Mismatch(
                        kind="resync_skipped",
                        detail="there is no structured content to serialize into the text",
                    )
                )
            else:
                try:
                    json.loads(text)
                    rendered = json.dumps(structured)
                except ValueError:
                    mismatches.append(
                        Mismatch(
                            kind="resync_skipped",
                            detail="the upstream text is not JSON, so it was left as is",
                        )
                    )
        else:
            rendered = text

        mode = "strict" if strict else "permissive"
        if strict and mismatches:
            report = InjectionReport(mode=mode, outcome="rejected", mismatches=mismatches)
            return upstream_result, None, report
        report = InjectionReport(
            mode=mode,
            outcome="applied_with_mismatches" if mismatches else "applied",
            mismatches=mismatches,
        )
        return (
            build_call_tool_result(
                ResponseBody(
                    text=rendered,
                    structured_content=structured,
                    is_error=upstream_result.is_error,
                )
            ),
            upstream_body,
            report,
        )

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
