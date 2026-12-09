"""MCP server entrypoint for medmcp-totalsegmentator."""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_totalsegmentator import __version__
from medmcp_totalsegmentator.effects import tool_effect
from medmcp_totalsegmentator.tools.body_composition import measure_body_composition
from medmcp_totalsegmentator.tools.body_composition_batch import (
    body_composition_batch_status,
    measure_body_composition_batch,
    stop_body_composition_batch,
)
from medmcp_totalsegmentator.tools.catalog import (
    find_structures,
    list_segmentation_tasks,
    list_task_structures,
)
from medmcp_totalsegmentator.tools.ct_series import check_ct_series
from medmcp_totalsegmentator.tools.segmentation import segment_anatomy

mcp = FastMCP("medmcp-totalsegmentator")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

mcp.add_tool(segment_anatomy, **tool_effect("writes_new"))
mcp.add_tool(list_segmentation_tasks, **tool_effect("read_only"))
mcp.add_tool(list_task_structures, **tool_effect("read_only"))
mcp.add_tool(find_structures, **tool_effect("read_only"))
mcp.add_tool(measure_body_composition, **tool_effect("writes_new"))
mcp.add_tool(check_ct_series, **tool_effect("read_only"))
mcp.add_tool(measure_body_composition_batch, **tool_effect("writes_new"))
mcp.add_tool(body_composition_batch_status, **tool_effect("read_only"))
mcp.add_tool(stop_body_composition_batch, **tool_effect("writes_new"))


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
    mcp.run(transport="stdio")
