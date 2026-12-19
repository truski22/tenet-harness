"""Model Context Protocol adapters (optional ``mcp`` extra).

``pip install tenet-harness[mcp]``, then use an MCP server's tools as a :class:`Toolset`
(:class:`McpClient`) or offer your toolsets to MCP clients (:func:`toolset_server`)::

    from tenet_harness.mcp import McpClient, toolset_server
"""

try:
    from .client import McpClient, McpError, effect_from_annotations, memory_transport, schema_model
    from .server import ApprovalQuery, serve_stdio, toolset_server
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the minimal-install CI job
    if (exc.name or "").partition(".")[0] != "mcp":
        raise
    raise ModuleNotFoundError(
        "tenet_harness.mcp needs the mcp extra: pip install 'tenet-harness[mcp]'", name=exc.name
    ) from exc

__all__ = [
    "ApprovalQuery",
    "McpClient",
    "McpError",
    "effect_from_annotations",
    "memory_transport",
    "schema_model",
    "serve_stdio",
    "toolset_server",
]
