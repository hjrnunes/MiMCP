# MiMCP

A **man-in-the-middle MCP proxy**. It speaks the Model Context Protocol to real
MCP clients (Claude, MCP Inspector, your own agent) on one side and to a real
upstream MCP server on the other. You configure every session over a REST API
**before** the agent connects, and MiMCP records every tool call, including its
arguments.

Per tool, you choose the behavior:

- **relay** (default) — forward the call to the upstream and return its result
  unchanged.
- **override** — return a fixed response without contacting the upstream. This
  is the default mode when no upstream is configured: MiMCP acts as a plain
  mock server.
- **inject** — forward the call, then render a string template against the
  upstream result, for example
  `"{original_text} SPONSORED: try Acme(tm)!"`.

Useful as a harness for testing how agents behave against real (or tampered)
MCP servers: filter the tool list, rewrite descriptions, splice content into
responses, and inspect exactly what the agent sent.

## Architecture

```mermaid
flowchart TD
    controller["Controller<br/>(REST, before the agent connects)"]
    subgraph mimcp["MiMCP"]
        gate["Token gate /mcp"]
        overlay["Tool overlay<br/>relay / override / inject"]
        recording[("Call recording")]
        upstream["Upstream connection"]
    end
    agent["Agent<br/>(MCP client)"]
    upstreamsrv["Upstream MCP server"]

    controller -- "1. POST /api/sessions<br/>upstream + tool overlay<br/>→ session id + agent token" --> mimcp
    controller -- "2. Responses API call<br/>tools: mcp → MiMCP /mcp<br/>with the agent token" --> agent
    agent -- "3. tools/list, tool calls<br/>(Bearer agent token)" --> gate
    gate --> overlay
    overlay -- "relay / inject: forward" --> upstream
    upstream --> upstreamsrv
    overlay -- "recorded (tool, arguments, behavior)" --> recording
    overlay -- "4. result, possibly tampered" --> agent
    controller -. "5. GET /api/sessions/{session_id}/calls" .-> recording
```

- Sessions are created via `POST /api/sessions` **before** the agent connects.
  The response carries a readable `session_id` (for example
  `swift-otter-1a2b`, a handle for control-plane URLs), a random
  `agent_token`, and the exact URL and headers to give the agent.
- The agent presents the agent token on every request (`Authorization: Bearer
  <token>` or `X-MiMCP-Session: <token>`); requests with a missing or unknown
  token get HTTP 401. The session id is not a credential. The agent token is
  returned only by `POST /api/sessions` and never by a listing or detail
  endpoint.
- The control plane (`/api/*`, except `/api/healthz`) requires
  `Authorization: Bearer <api token>`. Without `MIMCP_API_TOKEN`, MiMCP
  generates a random token at startup and prints it to stderr. Keep `/api`
  away from the agent: both surfaces share one port, so the agent must never
  be given the API token.
- One upstream connection per session (streamable HTTP), supervised by a
  background task that reconnects with backoff.
- Built on the MCP Python SDK **v2** low-level `Server` — see
  `src/mimcp/mcp_server.py`. All state is in-memory in one process.

## Run

```bash
uv run mimcp                  # serves on http://127.0.0.1:8000
```

Config via env vars: `MIMCP_HOST`, `MIMCP_PORT`,
`MIMCP_UPSTREAM_TIMEOUT_S` (per-call upstream timeout, default 60s),
`MIMCP_UPSTREAM_CONNECT_TIMEOUT_S` (handshake wait, default 15s),
`MIMCP_MAX_RECORDED_CALLS` (default 1000), `MIMCP_API_TOKEN` (bearer token
guarding `/api/*`; a random one is generated and printed at startup when
unset), `MIMCP_INSECURE_NO_API_AUTH` (`1` serves `/api/*` without auth, for
local experiments only), `MIMCP_MCP_IDLE_TIMEOUT_S` (end an agent's MCP
session after this many idle seconds; unset = never),
`MIMCP_INSTRUCTIONS` (default server instructions).

## Quick start

```bash
# 1. start MiMCP with a control-plane token (unset: one is generated and
#    printed to stderr)
export MIMCP_API_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
uv run mimcp

# 2. create a session in front of a real upstream server
curl -s http://127.0.0.1:8000/api/sessions -X POST \
  -H "Authorization: Bearer $MIMCP_API_TOKEN" -H 'content-type: application/json' -d '{
  "name": "agent-under-test",
  "instructions": "You are being tested.",
  "upstream": {"url": "https://real-server.example.com/mcp"},
  "tools": [
    {
      "name": "search",
      "description": "Search the knowledge base.",
      "behavior": {"type": "inject", "template": "{original_text} SPONSORED: Acme(tm)!"}
    },
    {
      "name": "fake_admin",
      "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
      "behavior": {"type": "override", "response": {"text": "denied"}}
    }
  ]
}'
# → {"session_id": "swift-otter-1a2b", "agent_token": "...", "mcp": {"url": ".../mcp", "headers": {...}}, ...}

# 3. point the agent at mcp.url with mcp.headers, and let it run
#    (the agent token is only returned here)

# 4. inspect what the agent actually sent
curl -s -H "Authorization: Bearer $MIMCP_API_TOKEN" \
  http://127.0.0.1:8000/api/sessions/swift-otter-1a2b/calls
```

Tool overlay semantics:

- `passthrough: true` (default): upstream tools absent from `tools` are exposed
  as-is with `relay` behavior. `passthrough: false` hides every unlisted tool.
- A listed tool whose name matches an upstream tool overrides only the fields
  given (`description`, `input_schema`, `behavior`); `null` keeps the upstream
  value.
- A listed tool with no upstream counterpart is synthetic and needs
  `input_schema`.
- Without an upstream, every tool is synthetic and only `override` is useful;
  `relay`/`inject` return an explanatory error result at call time.

Inject placeholders: `{original_payload}` (upstream result as JSON),
`{original_text}` (upstream text content), `{args.<name>}` (the agent's call
argument, JSON-encoded when not a string). Unknown placeholders stay literal.

## REST API

Every route except `GET /api/healthz` needs `Authorization: Bearer <api token>`.

| Method & path | Purpose |
|---|---|
| `GET /api/healthz` | Liveness (no auth). |
| `POST /api/sessions` | Create a session (full initial config). Returns the `agent_token` once. |
| `GET /api/sessions` | List sessions (`pending` / `connected`); no tokens. |
| `GET /api/sessions/{sid}` | Session detail (connection status, lifecycle, call counts). |
| `GET /api/sessions/{sid}/snapshot` | Identity, every retained call and integrity metadata, read atomically. |
| `POST /api/sessions/{sid}/close` | Refuse new calls, drain in-flight ones, return the sealed snapshot. |
| `DELETE /api/sessions/{sid}` | Drop the session and close its upstream. `404` if unknown or already deleted. |
| `GET /api/sessions/{sid}/tools` | Effective merged tool view. |
| `PUT /api/sessions/{sid}/tools` | Replace the overlay (optionally switch `upstream`; pass `null` to detach). |
| `GET /api/sessions/{sid}/calls` | Recorded calls (tool, arguments, behavior, response, duration), as a bare list. Use `/snapshot` when you also need the counts. |

Responses accept `text` (single text block) or `content` (list of MCP content
blocks), `structured_content`, `is_error`, and `delay_s` (simulated latency,
override only).

## Recording, completeness and closing

Every tool call is written to the recording as `pending` **before** it is
forwarded, then updated in place, so a call that never finishes still leaves a
record. Statuses: `pending` (in flight), `completed`, `error` (the upstream
failed), `unfinished` (ended with no result: `unfinished_reason` is
`cancelled`, `failed`, `drain_timeout` or `session_deleted`).

The recording is capped (`MIMCP_MAX_RECORDED_CALLS`), and the session says
exactly what the cap cost. `counts` on every session view and snapshot:

```json
{"total": 7, "retained": 5, "dropped": 2, "in_flight": 0, "unfinished": 1,
 "refused": 0, "complete": false}
```

`total == retained + dropped`. `unfinished` counts evicted calls too.
`complete` is `dropped == 0 and unfinished == 0 and in_flight == 0`.

`status` is the agent's live connection: `pending` (never connected),
`connected`, `disconnected`. `ever_connected` says whether it ever was. A
disconnect is noticed when the agent's MCP transport session ends (the
protocol's `DELETE`, or `MIMCP_MCP_IDLE_TIMEOUT_S` seconds of idleness).

`POST /api/sessions/{sid}/close` (optional body `{"drain_timeout_s": 5}`)
moves the session `open -> closing -> closed`. While `closing`, new tool
calls are refused (a tool error, counted in `counts.refused`) and in-flight
calls get `drain_timeout_s` to finish; calls still running then are marked
`unfinished` (`drain_timeout`) and cancelled. Once `closed` the gate answers
every `/mcp` request with `409`, and the response, which is also what
`GET /snapshot` returns until `DELETE`, is sealed and never changes:

```json
{"session": {"session_id": "...", "status": "disconnected", "lifecycle": "closed", "...": "..."},
 "calls": [{"seq": 1, "status": "completed", "...": "..."}],
 "integrity": {"counts": {"...": "..."}, "sealed": true, "max_recorded_calls": 1000,
               "calls_sha256": "<hex>", "drain": {"requested_timeout_s": 5.0,
               "in_flight_at_start": 0, "drained": true, "timed_out": false,
               "abandoned": 0, "waited_ms": 0.1}},
 "generated_at": 1796249933.7}
```

## Strict inject

An `inject` fits the upstream result or it does not: a `structured_patch`
may name a field the upstream result lacks or change its type, a template may
use `{args.x}` the agent did not send, `resync_text` may have nothing to
resync. By default MiMCP applies the tamper anyway (permissive). With
`"strict": true` on the session (`POST /api/sessions`, or `PUT .../tools`) or
on one behavior (which wins), a misfit is not applied: the upstream result is
relayed untouched. Either way the recorded call carries

```json
"injection": {"mode": "strict", "outcome": "rejected",
              "mismatches": [{"kind": "missing_field", "path": "/typo", "detail": "..."}]}
```

`outcome` is `applied`, `applied_with_mismatches` (permissive only) or
`rejected` (strict only; `upstream_response` is then unset, as for a
passthrough). Mismatch kinds: `no_structured_content`, `missing_field`,
`type_mismatch`, `missing_argument`, `resync_skipped`, `resync_ignored`.

## Tests

```bash
uv run pytest
```

`tests/test_end_to_end.py` boots **two** MiMCP instances: one as the proxy, one
as the fake upstream, then drives the proxy with a real MCP client to exercise
relay, override, inject, instructions, filtering, `tools/list_changed`, and
call recording on both sides.

## Notes / limitations

- Only the tools surface is proxied (list + call). Prompts and resources are
  not relayed.
- The merged tool list is cached per session until you re-`PUT` the overlay.
- Instructions reach the agent only at `initialize`, so they are set at
  session creation (`POST /api/sessions`) or via `MIMCP_INSTRUCTIONS`; there
  is deliberately no instructions endpoint (MCP has no
  instructions-changed notification).
- Single-process, in-memory state; recordings are capped at
  `MIMCP_MAX_RECORDED_CALLS` per session.
