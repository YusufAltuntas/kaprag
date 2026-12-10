"""The MCP agent pipeline (kaprag.agent.mcp_agent) with a scripted agent: the fake LLM
client calls the real in-process MCP server like the model would. No GPU, DB or LLM."""

import asyncio
import json

import pytest

pytest.importorskip("mcp")
from mcp import Client  # noqa: E402

from kaprag.access.roles import PUBLIC  # noqa: E402
from kaprag.access.rules import DocumentAccess  # noqa: E402
from kaprag.agent.mcp_agent import (  # noqa: E402
    _RAG_RULES,
    OUTPUT_SCHEMA,
    SYSTEM_PROMPT,
    TOOL_NAMES,
    AgentAnswer,
    AgentOutputError,
    McpAgentConfig,
    McpAgentPipeline,
    parse_mcp_agent_config,
)
from kaprag.eval.pipeline import RetrievedItem, resolve_factory  # noqa: E402
from kaprag.llm import AgentResponse, AgentResult, Usage  # noqa: E402
from kaprag.rag.generate import SYSTEM_PROMPT as RAG_SYSTEM_PROMPT  # noqa: E402
from kaprag.rag.retriever import RankedChunk  # noqa: E402
from kaprag.serve.mcp_server import ReportTools  # noqa: E402

MANIFEST = (
    "doc_id,bank,year,url,sha256,pages,source_note\n"
    "akbank-2024,akbank,2024,https://example.invalid/a.pdf,abc,300,\n"
)


class FakeRetriever:
    def retrieve(self, question, k, where=None):
        return [
            RankedChunk(
                RetrievedItem(
                    chunk_id=f"akbank-2024:fixed:{n}",
                    doc="akbank-2024",
                    page_start=page,
                    page_end=page + span,
                    score=1.0 / n,
                    text=f"parça {n}",
                )
            )
            for n, (page, span) in enumerate([(47, 0), (155, 1)], start=1)
        ][:k]

    def close(self):
        pass


@pytest.fixture
def tools(tmp_dir):
    manifest = tmp_dir / "manifest.csv"
    manifest.write_text(MANIFEST, encoding="utf-8")
    pymupdf = tmp_dir / "parsed" / "pymupdf"
    pymupdf.mkdir(parents=True)
    (pymupdf / "akbank-2024.jsonl").write_text(
        json.dumps({"page": 228, "text": "Grubun net kârı 42.366.116"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return ReportTools(
        "risk",
        retriever_factory=FakeRetriever,
        manifest_path=manifest,
        parsed_dir=tmp_dir / "parsed",
        access_loader=lambda doc: DocumentAccess({p: PUBLIC for p in range(1, 301)}),
    )


class ScriptedAgent:
    """A stand-in LLM client: calls the given tools through the request's MCP server,
    then returns `structured` as the agent's final answer."""

    def __init__(self, calls, structured):
        self.script = calls
        self.structured = structured
        self.requests = []

    def __call__(self):
        return self

    async def run_agent(self, request, *, tags=None):
        self.requests.append((request, tags))
        async with Client(request.mcp_servers["kaprag"]) as client:
            for name, args in self.script:
                await client.call_tool(name, args)
        response = AgentResponse(
            text="",
            structured=self.structured,
            usage=Usage(),
            model_usage={},
            turns=len(self.script) + 1,
        )
        return AgentResult(response=response, latency_ms=1.0, attempts=1, cost_usd=0.0)


def answer(**overrides):
    fields = {
        "answer": "Akbank'ın 2024 konsolide net kârı 42.362 milyon TL.",
        "value": "42.362",
        "unit": "milyon TL",
        "basis": "konsolide",
        "citations": [
            {"doc": "akbank-2024", "page": 47},
            {"doc": "akbank-2024", "page": 156},  # inside chunk 2's span 155-156
            {"doc": "akbank-2024", "page": 47},  # duplicate
            {"doc": "akbank-2024", "page": 999},  # never seen: dropped
        ],
        "abstained": False,
        "clarification": None,
    }
    fields.update(overrides)
    return fields


SEARCH_AND_READ = [
    ("search_reports", {"query": "dönem net kârı", "k": 2, "bank": "akbank", "year": 2024}),
    ("get_page", {"doc_id": "akbank-2024", "page": 228}),
    ("search_reports", {"query": "net kâr", "k": 1}),  # repeats chunk 1: de-duplicated
]


def run(pipeline, question="Akbank'ın 2024 net kârı?", **kwargs):
    return asyncio.run(pipeline.run(question, tags={"qid": "q1", "run": "r"}, **kwargs))


def make(tools, agent, **config):
    return McpAgentPipeline(McpAgentConfig(model="claude-haiku-5-5", **config), tools, agent)


def test_prompt_keeps_the_rag_answer_rules_and_drops_numbered_sources():
    assert _RAG_RULES in RAG_SYSTEM_PROMPT
    assert SYSTEM_PROMPT.endswith(_RAG_RULES)
    assert "[n]" not in SYSTEM_PROMPT


def test_output_schema_matches_the_answer_model():
    assert set(OUTPUT_SCHEMA["properties"]) == set(AgentAnswer.model_fields)
    assert set(OUTPUT_SCHEMA["required"]) == set(AgentAnswer.model_fields)


def test_run_maps_the_answer_and_records_what_the_tools_returned(tools):
    agent = ScriptedAgent(SEARCH_AND_READ, answer())
    output = run(make(tools, agent, max_turns=7))

    request, tags = agent.requests[0]
    assert tags == {"qid": "q1", "run": "r", "step": "agent"}
    assert request.allowed_tools == TOOL_NAMES
    assert (request.model, request.max_turns) == ("claude-haiku-5-5", 7)
    assert request.prompt == "Soru: Akbank'ın 2024 net kârı?"

    assert output.answer.value == 42_362_000_000
    assert output.answer.unit == "TL"
    assert output.answer.basis == "konsolide"
    assert [(c.doc, c.page) for c in output.answer.citations] == [
        ("akbank-2024", 47),
        ("akbank-2024", 156),
    ]
    assert output.debug["unseen_citations"] == [{"doc": "akbank-2024", "page": 999}]
    assert [i.chunk_id for i in output.retrieved] == [
        "akbank-2024:fixed:1",
        "akbank-2024:fixed:2",
        "akbank-2024:page:228",
    ]
    agent_debug = output.debug["agent"]
    assert (agent_debug["searches"], agent_debug["page_reads"], agent_debug["turns"]) == (2, 1, 4)
    assert agent_debug["tool_calls"][0]["returned"] == 2


def test_refused_tool_calls_are_recorded_and_the_run_goes_on(tools):
    agent = ScriptedAgent([("get_page", {"doc_id": "yok-2024", "page": 1})], answer(citations=[]))
    output = run(make(tools, agent))
    assert "Unknown doc_id" in output.debug["agent"]["tool_calls"][0]["error"]
    assert output.retrieved == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"abstained": True, "answer": "Raporlarda yok."},
        {"clarification": "Hangi bankayı soruyorsunuz?"},
    ],
)
def test_abstention_or_clarification_carries_no_value_or_citations(tools, overrides):
    output = run(make(tools, ScriptedAgent(SEARCH_AND_READ, answer(**overrides))))
    assert (output.answer.value, output.answer.unit, output.answer.citations) == (None, None, [])


def test_unparseable_value_keeps_the_text_and_reports_why(tools):
    agent = ScriptedAgent(SEARCH_AND_READ, answer(value="kırk iki", unit="milyon TL"))
    output = run(make(tools, agent))
    assert output.answer.value is None
    assert output.debug["normalization_error"]


def test_invalid_structured_output_is_an_error(tools):
    with pytest.raises(AgentOutputError):
        run(make(tools, ScriptedAgent([], {"answer": 3, "extra": True})))


def test_a_different_caller_role_is_refused(tools):
    with pytest.raises(ValueError, match="fixed by its config"):
        run(make(tools, ScriptedAgent([], answer())), access_role="public")


def test_config_validation():
    assert parse_mcp_agent_config({"model": "claude-haiku-5-5"}).role == "risk"
    with pytest.raises(ValueError, match="unknown role"):
        parse_mcp_agent_config({"model": "claude-haiku-5-5", "role": "admin"})
    with pytest.raises(ValueError, match="invalid mcp_agent"):
        parse_mcp_agent_config({"model": "claude-haiku-5-5", "retrieve_k": 5})


def test_factory_is_registered():
    from kaprag.agent import mcp_agent

    assert resolve_factory("mcp_agent") is mcp_agent.build
