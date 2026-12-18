"""Model Context Protocol adapters (optional ``mcp`` extra): use an MCP server's tools as a :class:`Toolset`.

``pip install tenet-harness[mcp]``, then::

    from tenet_harness.mcp import McpClient
"""

try:
    from .client import McpClient, McpError, effect_from_annotations, memory_transport, schema_model
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the minimal-install CI job
    if (exc.name or "").partition(".")[0] != "mcp":
        raise
    raise ModuleNotFoundError(
        "tenet_harness.mcp needs the mcp extra: pip install 'tenet-harness[mcp]'", name=exc.name
    ) from exc

__all__ = ["McpClient", "McpError", "effect_from_annotations", "memory_transport", "schema_model"]
