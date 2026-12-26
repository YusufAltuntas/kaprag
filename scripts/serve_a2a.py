"""Run the kaprag agent as an A2A server (kaprag.serve.a2a_server) on 127.0.0.1.

Needs the database, the parsed pages and the `ml` group, like the MCP server:

    uv run --group ml python scripts/serve_a2a.py                    # role public, port 8020
    uv run --group ml python scripts/serve_a2a.py --role analyst --retrieval-config hybrid

Then, from another terminal: `uv run python scripts/ask_a2a.py "..."`.

The role is the server's SIMULATED access role, fixed for its lifetime. `--config` is an
`mcp_agent` config; `--retrieval-config` replaces the retrieval stack its tools use. The
LLM backend is LLM_BACKEND, which must support agent runs (`claude_code`).

There is no authentication, so there is no option to listen on another address.
"""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

from kaprag.access.roles import ROLES
from kaprag.corpus import REPO_ROOT

HOST = "127.0.0.1"
DEFAULT_PORT = 8020


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the kaprag agent as an A2A server.")
    parser.add_argument("--role", choices=ROLES, default="public", help="simulated access role")
    parser.add_argument("--config", default="mcp_agent_haiku", help="an mcp_agent configs/<name>")
    parser.add_argument("--retrieval-config", default=None, help="default: the config's own")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv(REPO_ROOT / ".env", override=False)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import uvicorn

    from kaprag.agent.mcp_agent import build
    from kaprag.eval.config import load_config
    from kaprag.eval.pipeline import PipelineContext
    from kaprag.llm import create_client
    from kaprag.serve.a2a_server import build_app

    params = {**load_config(args.config).pipeline.params, "role": args.role}
    if args.retrieval_config:
        params["retrieval_config"] = args.retrieval_config
    llm = create_client()
    print(f"loading the retrieval models (config {params['retrieval_config']})...", flush=True)
    pipeline = build(PipelineContext(params=params, llm=lambda: llm))
    base_url = f"http://{HOST}:{args.port}"
    print(f"kaprag A2A agent: {base_url}, role {args.role}, model {params['model']}", flush=True)
    uvicorn.run(build_app(pipeline, base_url), host=HOST, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
