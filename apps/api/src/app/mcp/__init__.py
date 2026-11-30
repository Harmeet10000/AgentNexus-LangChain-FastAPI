"""Lazy-export module: imports are deferred to __getattr__ to keep startup light."""

__all__ = [
    "MCPClientManager",
    "MCPClientServerConfig",
    "MCPHTTPTransport",
    "MCPServerHandle",
    "MCPToolCatalogEntry",
    "MCPToolResponse",
    "bind_mcp_parent_app",
    "exchange_subject_token_for_mcp_token",
    "get_mcp_http_app",
    "get_mcp_server",
    "get_stored_mcp_tokens",
    "parse_mcp_http_transport",
    "run_mcp_server",
    "serve_mcp",
    "set_stored_mcp_tokens",
    "stop_mcp",
    "wrap_mcp_interaction_errors",
]


def __getattr__(name: str):
    if name in {
        "exchange_subject_token_for_mcp_token",
        "get_stored_mcp_tokens",
        "set_stored_mcp_tokens",
        "wrap_mcp_interaction_errors",
    }:
        from app.mcp.client.auth import (  # noqa: PLC0415 — lazy __getattr__ export avoids loading heavy MCP modules at import time
            exchange_subject_token_for_mcp_token,
            get_stored_mcp_tokens,
            set_stored_mcp_tokens,
            wrap_mcp_interaction_errors,
        )

        return {
            "exchange_subject_token_for_mcp_token": exchange_subject_token_for_mcp_token,
            "get_stored_mcp_tokens": get_stored_mcp_tokens,
            "set_stored_mcp_tokens": set_stored_mcp_tokens,
            "wrap_mcp_interaction_errors": wrap_mcp_interaction_errors,
        }[name]

    if name == "MCPClientManager":
        from app.mcp.client.manager import (  # noqa: PLC0415 — lazy __getattr__ export avoids loading heavy MCP modules at import time
            MCPClientManager,
        )

        return MCPClientManager

    if name in {
        "MCPClientServerConfig",
        "MCPHTTPTransport",
        "MCPToolCatalogEntry",
        "MCPToolResponse",
        "parse_mcp_http_transport",
    }:
        from app.mcp.common.models import (  # noqa: PLC0415 — lazy __getattr__ export avoids loading heavy MCP modules at import time
            MCPClientServerConfig,
            MCPHTTPTransport,
            MCPToolCatalogEntry,
            MCPToolResponse,
            parse_mcp_http_transport,
        )

        return {
            "MCPClientServerConfig": MCPClientServerConfig,
            "MCPHTTPTransport": MCPHTTPTransport,
            "MCPToolCatalogEntry": MCPToolCatalogEntry,
            "MCPToolResponse": MCPToolResponse,
            "parse_mcp_http_transport": parse_mcp_http_transport,
        }[name]

    if name in {"MCPServerHandle", "serve_mcp", "stop_mcp"}:
        from app.mcp.lifespan_mcp import (  # noqa: PLC0415 — lazy __getattr__ export avoids loading heavy MCP modules at import time
            MCPServerHandle,
            serve_mcp,
            stop_mcp,
        )

        return {
            "MCPServerHandle": MCPServerHandle,
            "serve_mcp": serve_mcp,
            "stop_mcp": stop_mcp,
        }[name]

    if name == "get_mcp_server":
        from app.mcp.server.factory import (  # noqa: PLC0415 — lazy __getattr__ export avoids loading heavy MCP modules at import time
            get_mcp_server,
        )

        return get_mcp_server

    if name in {"get_mcp_http_app", "run_mcp_server"}:
        from app.mcp.server.http import (  # noqa: PLC0415 — lazy __getattr__ export avoids loading heavy MCP modules at import time
            get_mcp_http_app,
            run_mcp_server,
        )

        return {
            "get_mcp_http_app": get_mcp_http_app,
            "run_mcp_server": run_mcp_server,
        }[name]

    if name == "bind_mcp_parent_app":
        from app.mcp.server.tools import (  # noqa: PLC0415 — lazy __getattr__ export avoids loading heavy MCP modules at import time
            bind_mcp_parent_app,
        )

        return bind_mcp_parent_app

    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
