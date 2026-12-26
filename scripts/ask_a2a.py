"""Ask the analyst agent (kaprag.agent.a2a_analyst) a multi-part question.

The analyst talks to a running kaprag A2A server (`scripts/serve_a2a.py`) and to nothing
else: no database, no `ml` group.

    uv run python scripts/ask_a2a.py "Akbank ile Garanti BBVA'nın 2024 net kârını karşılaştır"
    uv run python scripts/ask_a2a.py --log runs/<run>/messages.jsonl "..."

When kaprag needs more information, the question is shown here and the reply typed (or
piped) on stdin continues the same task; an empty line gives up on that sub-question.
`--log` writes every A2A message as one JSON line.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from kaprag.agent.a2a_analyst import DEFAULT_MODEL, Analyst, AnalystAnswer, DiscoveryError
from kaprag.llm import LLMError, create_client

DEFAULT_URL = "http://127.0.0.1:8020"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask a question answered through A2A.")
    parser.add_argument("question")
    parser.add_argument("--url", default=DEFAULT_URL, help="base URL of the A2A agent")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="plans and writes the answer")
    parser.add_argument("--log", type=Path, default=None, help="write the A2A messages here")
    return parser


class MessageLog:
    """Prints a line per A2A message and, with a path, appends the whole message to it."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def __call__(self, kind: str, payload: dict[str, Any]) -> None:
        now = datetime.now(UTC)
        print(f"  {now:%H:%M:%S} {kind}: {summary(payload)}", flush=True)
        if self.path is not None:
            row = {"ts": now.isoformat(), "kind": kind, "payload": payload}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summary(payload: dict[str, Any]) -> str:
    if "supportedInterfaces" in payload:
        return f"{payload['name']}, {payload['supportedInterfaces'][0]['url']}"
    if "parts" in payload:
        return payload["parts"][0]["text"]
    if "artifactUpdate" in payload:
        update = payload["artifactUpdate"]
        return f"task {update['taskId'][:8]} artifact '{update['artifact']['name']}'"
    if "statusUpdate" in payload:
        update = payload["statusUpdate"]
        return f"task {update['taskId'][:8]} {update['status']['state']}"
    if "task" in payload:
        return f"task {payload['task']['id'][:8]} {payload['task']['status']['state']}"
    return json.dumps(payload, ensure_ascii=False)


async def ask_person(question: str, asked: str) -> str | None:
    print(f"\n[ek bilgi gerekiyor] {question}\n{asked}\n> ", end="", flush=True)
    return (await asyncio.to_thread(sys.stdin.readline)).strip() or None


def render(result: AnalystAnswer) -> str:
    lines = ["", result.answer, "", "Kaynaklar:"]
    lines += [f"  [{n}] {s.doc}, PDF s. {s.page}" for n, s in enumerate(result.sources, 1)]
    if not result.sources:
        lines.append("  yok")
    lines += ["", "Alt sorular:"]
    lines += [f"  {n}. ({s.status}) {s.question}" for n, s in enumerate(result.sub_answers, 1)]
    if result.calculations:
        lines += ["", "Hesaplar (kodla):", *(f"  {c}" for c in result.calculations)]
    return "\n".join(lines)


async def run(args: argparse.Namespace) -> int:
    analyst = Analyst(
        args.url,
        create_client(),
        model=args.model,
        on_input_required=ask_person,
        on_message=MessageLog(args.log),
    )
    try:
        print(render(await analyst.ask(args.question)))
    except (DiscoveryError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        await analyst.aclose()
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    return asyncio.run(run(build_parser().parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
