"""Launcher for the MCP server. Claude starts this file with an absolute path, so it
works regardless of the working directory Claude uses."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mxrag.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    main()
