"""kaprag's A2A server on a local port with a fake model and a fake search, for the A2A
tests: the pipeline, the MCP server, the A2A server and HTTP are real."""

import asyncio
import socket
import threading
import time
from contextlib import contextmanager

import httpx
import uvicorn
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from mcp import Client as McpClient

from kaprag.access.roles import PUBLIC
from kaprag.access.rules import DocumentAccess
from kaprag.agent.mcp_agent import McpAgentConfig, McpAgentPipeline
from kaprag.eval.pipeline import RetrievedItem
from kaprag.llm import AgentResponse, AgentResult, LLMCallError, Usage
from kaprag.rag.retriever import RankedChunk
from kaprag.serve.a2a_server import build_app
from kaprag.serve.mcp_server import ReportTools

AKBANK = "Akbank'ın 2024 konsolide net kârı ne kadardır?"
GARANTI = "Garanti BBVA'nın 2024 konsolide net kârı ne kadardır?"
MISSING = "Akbank'ın 2031 net kârı ne kadardır?"
VAGUE = "Akbank'ın net kârı ne kadardır?"
BROKEN = "hata"
SLOW = "yavaş"


class FakeRetriever:
    """One chunk per bank: akbank-2024 p. 47, garanti-2024 p. 60."""

    def retrieve(self, question, k, where=None):
        doc, page = ("garanti-2024", 60) if "Garanti" in question else ("akbank-2024", 47)
        return [
            RankedChunk(
                RetrievedItem(
                    chunk_id=f"{doc}:fixed:1",
                    doc=doc,
                    page_start=page,
                    page_end=page,
                    score=1.0,
                    text="parça",
                )
            )
        ]

    def close(self):
        pass


def reply(text, value=None, citations=(), **overrides):
    return {
        "answer": text,
        "value": value,
        "unit": None if value is None else "milyon TL",
        "basis": None if value is None else "konsolide",
        "citations": [{"doc": d, "page": p} for d, p in citations],
        "abstained": False,
        "clarification": None,
        **overrides,
    }


class FakeAgentModel:
    """Plays kaprag's model: searches through the request's real MCP server, then
    answers by what the question says."""

    def __init__(self):
        self.prompts = []

    def __call__(self):
        return self

    async def run_agent(self, request, *, tags=None):
        question = request.prompt.removeprefix("Soru: ")
        self.prompts.append(question)
        if question == BROKEN:
            raise LLMCallError("secret internals", attempts=3, usage=Usage())
        if question == SLOW:
            await asyncio.sleep(60)
        async with McpClient(request.mcp_servers["kaprag"]) as client:
            await client.call_tool("search_reports", {"query": question})
        return AgentResult(
            response=AgentResponse(
                text="",
                structured=self.answer(question),
                usage=Usage(),
                model_usage={},
                turns=2,
            ),
            latency_ms=1.0,
            attempts=1,
            cost_usd=0.0,
        )

    def answer(self, question):
        if "2031" in question:
            return reply("Raporlarda 2031 yok.", abstained=True)
        if "2024" not in question:
            return reply("", clarification="Hangi yılı soruyorsunuz?")
        if "Garanti" in question:
            return reply("92.175 milyon TL", "92.175", [("garanti-2024", 60)])
        return reply("42.366 milyon TL", "42.366", [("akbank-2024", 47), ("akbank-2024", 999)])


@contextmanager
def _serving(app_for):
    """Run `app_for(base_url)` with uvicorn on a free local port, in a thread."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    base_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app_for(base_url), log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@contextmanager
def serve_kaprag(tmp_dir, model):
    """Yields the base URL of a running server."""
    manifest = tmp_dir / "manifest.csv"
    manifest.write_text(
        "doc_id,bank,year,url,sha256,pages,source_note\n"
        "akbank-2024,akbank,2024,https://example.invalid/a.pdf,abc,300,\n"
        "garanti-2024,garanti,2024,https://example.invalid/g.pdf,def,200,\n",
        encoding="utf-8",
    )
    tools = ReportTools(
        "public",
        retriever_factory=FakeRetriever,
        manifest_path=manifest,
        parsed_dir=tmp_dir / "parsed",
        access_loader=lambda doc: DocumentAccess({p: PUBLIC for p in range(1, 301)}),
    )
    pipeline = McpAgentPipeline(McpAgentConfig(model="claude-haiku-5-5"), tools, model)
    with _serving(lambda base_url: build_app(pipeline, base_url)) as base_url:
        yield base_url


def with_client(url, fn):
    """Run `fn(client)` with an SDK client made from the server's Agent Card."""

    async def go():
        async with httpx.AsyncClient(timeout=20) as http:
            card = await A2ACardResolver(http, url).get_agent_card()
            return await fn(ClientFactory(ClientConfig(httpx_client=http)).create(card))

    return asyncio.run(go())
