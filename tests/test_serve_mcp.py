"""The MCP server (kaprag.serve.mcp_server) with a fake retriever and a tiny corpus:
no GPU, database or LLM."""

import asyncio
import json

import pytest

pytest.importorskip("mcp")
from mcp import Client  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from kaprag.access.roles import FOOTNOTES, PUBLIC, RISK  # noqa: E402
from kaprag.access.rules import DocumentAccess  # noqa: E402
from kaprag.eval.pipeline import RetrievedItem  # noqa: E402
from kaprag.rag.retriever import RankedChunk  # noqa: E402
from kaprag.serve.mcp_server import MAX_K, ReportTools, build_server  # noqa: E402

MANIFEST = (
    "doc_id,bank,year,url,sha256,pages,source_note\n"
    "akbank-2024,akbank,2024,https://example.invalid/a.pdf,abc,4,\n"
    "garanti-2023,garanti,2023,https://example.invalid/g.pdf,def,2,\n"
)
# akbank-2024: page 1 public, 2 risk, 3 footnotes, 4 public but its text is missing
ACCESS = {"akbank-2024": DocumentAccess({1: PUBLIC, 2: RISK, 3: FOOTNOTES, 4: PUBLIC})}


class FakeRetriever:
    def __init__(self):
        self.calls = []
        self.closed = 0

    def retrieve(self, question, k, where=None):
        self.calls.append((question, k, where))
        return [
            RankedChunk(
                RetrievedItem(
                    chunk_id="akbank-2024:fixed:7",
                    doc="akbank-2024",
                    page_start=1,
                    page_end=1,
                    score=0.91234567,
                    text="Net kâr 2024 yılında arttı.",
                )
            )
        ][:k]

    def close(self):
        self.closed += 1


def load_access(doc):
    if doc.doc_id not in ACCESS:
        raise FileNotFoundError("no docling output")
    return ACCESS[doc.doc_id]


@pytest.fixture
def corpus(tmp_dir):
    manifest = tmp_dir / "manifest.csv"
    manifest.write_text(MANIFEST, encoding="utf-8")
    pymupdf = tmp_dir / "parsed" / "pymupdf"
    pymupdf.mkdir(parents=True)
    rows = [{"page": n, "text": f"sayfa {n} metni"} for n in (1, 2, 3)]
    (pymupdf / "akbank-2024.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return manifest, tmp_dir / "parsed"


@pytest.fixture
def make_tools(corpus):
    manifest, parsed = corpus
    retriever = FakeRetriever()

    def make(role="public"):
        tools = ReportTools(
            role,
            retriever_factory=lambda: retriever,
            manifest_path=manifest,
            parsed_dir=parsed,
            access_loader=load_access,
        )
        tools.retriever = retriever
        return tools

    return make


def test_unknown_role_is_refused_at_start(make_tools):
    with pytest.raises(ValueError, match="unknown role"):
        make_tools("admin")


def test_list_reports_filters_by_bank_and_year(make_tools):
    tools = make_tools()
    assert [r.doc_id for r in tools.list_reports()] == ["akbank-2024", "garanti-2023"]
    assert [r.doc_id for r in tools.list_reports(bank="garanti")] == ["garanti-2023"]
    assert tools.list_reports(year=2024)[0].bank_name == "Akbank"
    assert tools.list_reports(bank="akbank", year=2023) == []


@pytest.mark.parametrize(
    ("role", "roles"), [("public", ["public"]), ("analyst", ["public", "analyst"])]
)
def test_search_ands_the_server_role_into_the_filter(make_tools, role, roles):
    tools = make_tools(role)
    hits = tools.search_reports("net kâr", k=3, bank="akbank", year=2024)
    question, k, where = tools.retriever.calls[0]
    assert (question, k) == ("net kâr", 3)
    assert dict(where.params) == {"f0": ["akbank"], "f1": [2024], "f2": roles}
    assert hits[0].rank == 1
    assert (hits[0].doc_id, hits[0].page_start, hits[0].year) == ("akbank-2024", 1, 2024)
    assert hits[0].bank_name == "Akbank"
    assert hits[0].score == 0.912346


def test_search_without_metadata_still_has_the_access_condition(make_tools):
    tools = make_tools()
    tools.search_reports("şube sayısı")
    assert dict(tools.retriever.calls[0][2].params) == {"f0": ["public"]}


@pytest.mark.parametrize("bad", [{"query": "  "}, {"query": "x" * 2001}, {"k": MAX_K + 1}])
def test_search_refuses_bad_input_before_retrieval(make_tools, bad):
    tools = make_tools()
    with pytest.raises(ToolError):
        tools.search_reports(**{"query": "net kâr", **bad})
    assert tools.retriever.calls == []


def test_retriever_loads_once_on_first_search_and_closes(make_tools):
    built = []
    tools = make_tools()
    retriever = tools.retriever
    tools._retriever_factory = lambda: built.append(1) or retriever
    tools.close()  # nothing loaded yet: nothing to close
    assert retriever.closed == 0 and built == []
    tools.search_reports("a")
    tools.search_reports("b")
    assert built == [1]
    tools.close()
    assert retriever.closed == 1


@pytest.mark.parametrize(
    ("role", "page", "visible"),
    [
        ("public", 1, True),
        ("public", 2, False),  # risk
        ("public", 3, False),  # footnotes
        ("analyst", 3, True),
        ("analyst", 2, False),
        ("risk", 2, True),
        ("risk", 3, True),
    ],
)
def test_get_page_follows_the_page_role(make_tools, role, page, visible):
    tools = make_tools(role)
    if visible:
        assert tools.get_page("akbank-2024", page).text == f"sayfa {page} metni"
    else:
        with pytest.raises(ToolError, match="not available to this server's role") as exc:
            tools.get_page("akbank-2024", page)
        assert "metni" not in str(exc.value)


def test_get_page_refuses_when_the_access_map_is_missing(make_tools):
    # garanti-2023 has no access map: fail closed, even for the risk role
    with pytest.raises(ToolError, match="not available to this server's role"):
        make_tools("risk").get_page("garanti-2023", 1)


@pytest.mark.parametrize(
    ("doc", "page", "message"),
    [
        ("../../.env", 1, "Unknown doc_id"),
        ("akbank-2024", 0, "out of range"),
        ("akbank-2024", 5, "out of range"),
        ("akbank-2024", 4, "not available locally"),
    ],
)
def test_get_page_errors(make_tools, doc, page, message):
    with pytest.raises(ToolError, match=message):
        make_tools("risk").get_page(doc, page)


def run(coro):
    return asyncio.run(coro)


def test_server_exposes_three_read_only_tools_without_a_role_argument(make_tools):
    async def go():
        async with Client(build_server(make_tools())) as client:
            return (await client.list_tools()).tools

    tools = run(go())
    assert sorted(t.name for t in tools) == ["get_page", "list_reports", "search_reports"]
    for tool in tools:
        assert "role" not in tool.input_schema.get("properties", {})
        assert tool.annotations.read_only_hint is True
    search = next(t for t in tools if t.name == "search_reports")
    assert search.input_schema["required"] == ["query"]


def test_server_call_returns_structured_results_and_tool_errors(make_tools):
    async def go():
        async with Client(build_server(make_tools())) as client:
            hits = await client.call_tool("search_reports", {"query": "net kâr", "k": 1})
            refused = await client.call_tool("get_page", {"doc_id": "akbank-2024", "page": 2})
            bad_k = await client.call_tool("search_reports", {"query": "x", "k": 99})
            return hits, refused, bad_k

    hits, refused, bad_k = run(go())
    assert not hits.is_error
    assert hits.structured_content["result"][0]["chunk_id"] == "akbank-2024:fixed:7"
    assert refused.is_error
    assert "not available to this server's role" in refused.content[0].text
    assert bad_k.is_error  # schema bound (le=MAX_K), refused before the tool runs
