"""Entry point: ``uv run mimcp`` / ``python -m mimcp``."""

from __future__ import annotations

import sys

import uvicorn

from .app import create_app
from .config import Settings


def main() -> None:
    settings = Settings.from_env()
    app = create_app(settings)
    if app.state.api_token_generated:
        print(
            "MiMCP: MIMCP_API_TOKEN is not set; generated a control-plane token "
            "for this run. Send it as 'Authorization: Bearer <token>' on /api/*:\n"
            f"  {app.state.settings.api_token}",
            file=sys.stderr,
            flush=True,
        )
    elif app.state.settings.insecure_no_api_auth:
        print(
            "MiMCP: WARNING: /api/* is served WITHOUT auth "
            "(MIMCP_INSECURE_NO_API_AUTH).",
            file=sys.stderr,
            flush=True,
        )
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
