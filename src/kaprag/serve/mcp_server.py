"""The report corpus as an MCP server: three read-only tools an agent calls itself.

    list_reports(bank?, year?)               which annual reports exist
    search_reports(query, k?, bank?, year?)  ranked chunks from the retrieval stack
    get_page(doc_id, page)                   the full text of one PDF page

Launch with `scripts/serve_mcp.py`. The transport is stdio: the client (e.g. Claude
Code) starts the server as its own subprocess and nothing listens on the network, so
the project rule for servers without authentication (`kaprag.serve.exposure`) holds by
construction. The server makes no LLM call: the client's model does the reasoning.

Access (SIMULATED roles, `kaprag.access`): the server runs as ONE role, fixed when it
starts. The role is not a tool argument, so the model can neither read nor choose its
own access, the MCP form of "the role never comes from the question or model output".

- `search_reports` ANDs the role's condition into the retrieval filter, so restricted
  chunks are excluded in SQL before ranking (as in the ask service).
- `get_page` reads the page text from the parsed files, outside the index, so it checks
  the page itself: the page's role set from the per-page map the chunk roles are built
  from (`kaprag.access.rules.DocumentAccess`) must be visible to the role. When that map
  cannot be loaded the page is refused: roles are never defaulted to public.

The retrieval models load on the first `search_reports` call, not at start, so the
client's connection handshake does not wait for them.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from kaprag.access.filter import access_filter
from kaprag.access.roles import can_see, effective_roles
from kaprag.access.rules import DocumentAccess
from kaprag.corpus import BANK_NAMES, DEFAULT_MANIFEST, Document, read_manifest
from kaprag.eval.config import CONFIG_DIR, load_config
from kaprag.parsing.outputs import DEFAULT_PARSED_DIR, iter_pages, parsed_path
from kaprag.rag.config import parse_rag_config
from kaprag.rag.retriever import Retriever, open_retriever
from kaprag.retrieval import SqlFilter
from kaprag.serve.service import MAX_QUESTION_CHARS

log = logging.getLogger(__name__)

CONFIG_ENV = "KAPRAG_MCP_CONFIG"
DEFAULT_CONFIG = "rerank"  # the best single-pass retrieval stack (hybrid + rerank)
DEFAULT_K = 5
MAX_K = 20

Bank = Literal[tuple(BANK_NAMES)]  # type: ignore[valid-type]  # the manifest bank ids
AccessLoader = Callable[[Document], DocumentAccess]


class ReportView(BaseModel):
    doc_id: str
    bank: str
    bank_name: str
    year: int  # the report year
    pages: int | None  # PDF page count; None when the PDF is not downloaded


class ChunkView(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    bank_name: str | None
    year: int | None
    page_start: int  # 1-based PDF page index, inclusive
    page_end: int
    score: float
    text: str


class PageView(BaseModel):
    doc_id: str
    bank_name: str
    year: int
    page: int  # 1-based PDF page index
    pages: int | None
    text: str


def retriever_from_config(name: str, config_dir: Path = CONFIG_DIR) -> Retriever:
    """The retrieval stack of `configs/<name>.yaml`, exactly as the eval harness builds it:
    a `rag` config's params, or the `rag` block of a `router` config. Loads the models."""
    config = load_config(name, config_dir)
    params = dict(config.pipeline.params)
    if config.pipeline.factory == "router":
        params = params["rag"]
    elif config.pipeline.factory != "rag":
        raise ValueError(f"config {name!r} has no RAG retrieval stack")
    return open_retriever(parse_rag_config(params))


def _load_access(doc: Document) -> DocumentAccess:
    from kaprag.index.build import load_document_access

    return load_document_access(doc)


class ReportTools:
    """The tool logic, independent of MCP wiring (tests call it directly).

    Every refusal is a `ToolError`, whose message the model reads; it never includes
    restricted text."""

    def __init__(
        self,
        role: str,
        *,
        retriever_factory: Callable[[], Retriever],
        manifest_path: Path = DEFAULT_MANIFEST,
        parsed_dir: Path = DEFAULT_PARSED_DIR,
        access_loader: AccessLoader = _load_access,
    ) -> None:
        effective_roles(role)  # refuse an unknown role before anything starts
        self.role = role
        self.parsed_dir = Path(parsed_dir)
        self._docs = {d.doc_id: d for d in read_manifest(manifest_path)}
        self._retriever_factory = retriever_factory
        self._retriever: Retriever | None = None
        self._lock = threading.Lock()
        self._access_loader = access_loader
        self._page_texts = lru_cache(maxsize=4)(self._read_page_texts)
        self._access = lru_cache(maxsize=16)(self._read_access)

    # list_reports

    def list_reports(self, bank: str | None = None, year: int | None = None) -> list[ReportView]:
        return [
            ReportView(
                doc_id=d.doc_id,
                bank=d.bank,
                bank_name=BANK_NAMES.get(d.bank, d.bank),
                year=d.year,
                pages=d.pages,
            )
            for d in self._docs.values()
            if (bank is None or d.bank == bank) and (year is None or d.year == year)
        ]

    # search_reports

    def search_reports(
        self, query: str, k: int = DEFAULT_K, bank: str | None = None, year: int | None = None
    ) -> list[ChunkView]:
        query = (query or "").strip()
        if not query:
            raise ToolError("The query is empty.")
        if len(query) > MAX_QUESTION_CHARS:
            raise ToolError(f"The query is longer than {MAX_QUESTION_CHARS} characters.")
        if not 1 <= k <= MAX_K:
            raise ToolError(f"k must be between 1 and {MAX_K}.")
        where = SqlFilter()
        if bank is not None:
            where = where.any_of("bank", [bank])
        if year is not None:
            where = where.any_of("year", [year])
        where = access_filter(self.role, where)
        ranked = self.load().retrieve(query, k, where=where)
        views = []
        for rank, r in enumerate(ranked, start=1):
            doc = self._docs.get(r.item.doc)
            views.append(
                ChunkView(
                    rank=rank,
                    chunk_id=r.item.chunk_id,
                    doc_id=r.item.doc,
                    bank_name=None if doc is None else BANK_NAMES.get(doc.bank, doc.bank),
                    year=None if doc is None else doc.year,
                    page_start=r.item.page_start,
                    page_end=r.item.page_end,
                    score=round(r.item.score, 6),
                    text=r.item.text or "",
                )
            )
        return views

    def load(self) -> Retriever:
        """The retriever, built on first use (loads the models). A caller that wants the
        models loaded up front (the eval harness) calls this once."""
        with self._lock:
            if self._retriever is None:
                log.info("loading the retrieval models (first search)...")
                self._retriever = self._retriever_factory()
                log.info("retrieval ready")
            return self._retriever

    # get_page

    def get_page(self, doc_id: str, page: int) -> PageView:
        doc = self._docs.get(doc_id)
        if doc is None:
            raise ToolError(f"Unknown doc_id {doc_id!r}; list_reports gives the valid ids.")
        if page < 1 or (doc.pages is not None and page > doc.pages):
            raise ToolError(f"Page {page} is out of range for {doc_id} ({doc.pages} pages).")
        access = self._access(doc_id)
        if access is None or not can_see(access.pages_roles(page, page), self.role):
            raise ToolError(f"Page {page} of {doc_id} is not available to this server's role.")
        text = (self._page_texts(doc_id) or {}).get(page)
        if text is None:
            raise ToolError(f"The text of page {page} of {doc_id} is not available locally.")
        return PageView(
            doc_id=doc_id,
            bank_name=BANK_NAMES.get(doc.bank, doc.bank),
            year=doc.year,
            page=page,
            pages=doc.pages,
            text=text,
        )

    def _read_access(self, doc_id: str) -> DocumentAccess | None:
        try:
            return self._access_loader(self._docs[doc_id])
        except Exception:
            log.warning("no access map for %s: its pages are refused", doc_id, exc_info=True)
            return None

    def _read_page_texts(self, doc_id: str) -> dict[int, str] | None:
        path = parsed_path("pymupdf", doc_id, self.parsed_dir)
        if not path.is_file():
            return None
        return {p.page: p.text for p in iter_pages(path)}

    def close(self) -> None:
        with self._lock:
            if self._retriever is not None:
                self._retriever.close()
                self._retriever = None


def instructions(role: str) -> str:
    banks = ", ".join(BANK_NAMES.values())
    return (
        f"Annual reports (2023-2025) of four Turkish banks: {banks}. The reports are in "
        "Turkish; search in Turkish for best results, even for an English question. "
        "Start with search_reports; use get_page to read a whole page when a chunk is cut "
        "off or a number sits in a table. Cite every figure as (doc_id, page), page being "
        "the 1-based PDF page index. Report years are the period the report covers. If the "
        "reports do not contain the answer, say so instead of guessing.\n\n"
        f"This server runs with the SIMULATED access role '{role}' (the reports are public; "
        "roles are assigned by rule to demonstrate access filtering). Content restricted "
        "for the role is never returned; the role cannot be changed from a tool call."
    )


READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

BankArg = Annotated[Bank | None, Field(description="Only this bank (manifest bank id).")]
YearArg = Annotated[int | None, Field(description="Only this report year, e.g. 2024.")]


def lowlevel_server(server: MCPServer) -> Any:
    """The low-level `mcp.server.Server` behind `server`, which in-process hosts (the
    Claude Agent SDK's `sdk` server type) run directly. mcp 2.x exposes no public
    accessor for it."""
    return server._lowlevel_server


def build_server(tools: ReportTools) -> MCPServer:
    """An MCP server exposing `tools` (a `ReportTools` or an object with the same
    `role`, `list_reports`, `search_reports` and `get_page`). Sync tools run in worker
    threads."""
    server = MCPServer(name="kaprag", version="0.1.0", instructions=instructions(tools.role))

    @server.tool(annotations=READ_ONLY)
    def list_reports(bank: BankArg = None, year: YearArg = None) -> list[ReportView]:
        """List the annual reports in the corpus (doc_id, bank, year, page count)."""
        return tools.list_reports(bank, year)

    @server.tool(annotations=READ_ONLY)
    def search_reports(
        query: Annotated[
            str, Field(description="What to look for; Turkish works best, e.g. 'net kâr'.")
        ],
        k: Annotated[int, Field(ge=1, le=MAX_K, description="Number of chunks.")] = DEFAULT_K,
        bank: BankArg = None,
        year: YearArg = None,
    ) -> list[ChunkView]:
        """Search the reports: hybrid dense + Turkish full-text retrieval, reranked by a
        cross-encoder. Returns the best chunks with their doc_id and page span."""
        return tools.search_reports(query, k, bank, year)

    @server.tool(annotations=READ_ONLY)
    def get_page(
        doc_id: Annotated[str, Field(description="A doc_id from list_reports (akbank-2024).")],
        page: Annotated[int, Field(ge=1, description="1-based PDF page index.")],
    ) -> PageView:
        """Read the full plain text of one PDF page (tables lose their layout)."""
        return tools.get_page(doc_id, page)

    return server
