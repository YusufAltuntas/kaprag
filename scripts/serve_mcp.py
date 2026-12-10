"""Run the kaprag MCP server (kaprag.serve.mcp_server) over stdio.

An MCP client starts this as its own subprocess; the repo's `.mcp.json` registers it
for Claude Code. By hand (the `ml` group loads the retrieval models):

    uv run --group ml python scripts/serve_mcp.py                  # role public
    uv run --group ml python scripts/serve_mcp.py --role analyst --config hybrid

The role is the server's SIMULATED access role, fixed for its lifetime (see
`kaprag.access.roles`). The config (default $KAPRAG_MCP_CONFIG, else `rerank`) selects
the retrieval stack of `configs/<name>.yaml`. Needs the database (`DATABASE_URL`).
stdout carries the protocol; logs go to stderr.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from dotenv import load_dotenv

from kaprag.access.roles import ROLES
from kaprag.corpus import REPO_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the kaprag MCP server over stdio.")
    parser.add_argument("--role", choices=ROLES, default="public", help="simulated access role")
    parser.add_argument("--config", default=None, help="configs/<name>.yaml (default: rerank)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv(REPO_ROOT / ".env", override=False)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    from kaprag.serve.mcp_server import (
        CONFIG_ENV,
        DEFAULT_CONFIG,
        ReportTools,
        build_server,
        retriever_from_config,
    )

    config = args.config or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG
    tools = ReportTools(args.role, retriever_factory=lambda: retriever_from_config(config))
    logging.info("kaprag MCP server: role %s, retrieval config %s", args.role, config)
    try:
        build_server(tools).run("stdio")
    finally:
        tools.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
