"""Where the user's MedMCP workspace is: the file convention's detection.

A stack container gets exactly one bind mount from the core, the workspace
(``-v <ws>:<ws>``), and no environment. A host-native install inherits
``MEDMCP_WORKSPACE`` from the core instead. Both are handled by
:mod:`medmcp_totalsegmentator._outputs` (copied from medmcp-template); this module
re-exports them so the tools have one place to import from.
"""

from medmcp_totalsegmentator._outputs import detect_workspace_mount, workspace_root

__all__ = ["detect_workspace_mount", "workspace_root"]
