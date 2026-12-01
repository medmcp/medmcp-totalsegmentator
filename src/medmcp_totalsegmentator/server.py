"""MCP server entrypoint for medmcp-totalsegmentator."""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_totalsegmentator import __version__
from medmcp_totalsegmentator.effects import tool_effect
from medmcp_totalsegmentator.tools import _warm
from medmcp_totalsegmentator.tools.catalog import (
    find_structures,
    list_segmentation_tasks,
    list_task_structures,
)
from medmcp_totalsegmentator.tools.segmentation import RUNNER, RUNNER_PRELOAD, segment_anatomy

mcp = FastMCP("medmcp-totalsegmentator")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

mcp.add_tool(segment_anatomy, **tool_effect("writes_new", "gpu"))
mcp.add_tool(list_segmentation_tasks, **tool_effect("read_only", "cpu"))
mcp.add_tool(list_task_structures, **tool_effect("read_only", "cpu"))
mcp.add_tool(find_structures, **tool_effect("read_only", "cpu"))


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-totalsegmentator",
        "command": "medmcp-totalsegmentator",
        # A whole-body CT at full resolution is about a minute on a GPU but can run
        # into the tens of minutes on CPU, and a batch replay runs many in a row.
        "tool_timeout_sec": 7200.0,
        "skills_path": str(_pkg_files("medmcp_totalsegmentator") / "skills"),
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    if _warm.enabled():
        # Kept warm for a batch: import torch and TotalSegmentator while the server
        # starts answering, so the first segmentation does not wait for it.
        _warm.start(RUNNER, RUNNER_PRELOAD)
    mcp.run(transport="stdio")
