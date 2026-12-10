"""`McpAgentPipeline`: a Claude agent answering with the kaprag MCP tools (T15).

Registered in the harness as `mcp_agent`. Instead of a fixed retrieve -> generate
pipeline, the model searches the reports itself through the MCP server of
`kaprag.serve.mcp_server` (the same `build_server`, served in-process to the Claude
Agent SDK, so the retrieval models load once per run) and ends with the section 5
answer as structured output. It answers under the same behaviour rules as the RAG
pipeline (`kaprag.rag.generate.SYSTEM_PROMPT`), so the comparison measures the agent
loop, not different instructions.

Per question:

1. A fresh MCP server over a `RecordingTools` view of the run's shared `ReportTools`
   records every tool call of this question.
2. One agent run (`LLMClient.run_agent`, tagged `{**tags, "step": "agent"}`): at most
   `max_turns` turns, only the three kaprag tools, no built-in tool.
3. Code maps the reply to `SystemAnswer`: the value is normalised exactly as in the
   RAG pipeline (`kaprag.rag.postprocess.normalize_value`), and a citation survives
   only when the agent actually saw that page (a returned chunk's page span, or a
   page it read); the rest are dropped and reported.

`retrieved` (what the harness scores for retrieval) is every chunk and page the tools
returned, in call order, de-duplicated. Like the router's, it is the union of several
queries, so its page recall is not comparable with single-query configurations.

Access: the tools run as the config's `role` (default `risk`, which sees every chunk:
the gold set is scored without an access condition).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kaprag.access.roles import effective_roles
from kaprag.eval.answer import Citation, SystemAnswer
from kaprag.eval.pipeline import (
    PipelineContext,
    PipelineOutput,
    RetrievedItem,
    register_pipeline,
)
from kaprag.llm import AgentRequest, LLMClient
from kaprag.rag.generate import SYSTEM_PROMPT as RAG_SYSTEM_PROMPT
from kaprag.rag.postprocess import normalize_value
from kaprag.serve.mcp_server import (
    ChunkView,
    PageView,
    ReportTools,
    ReportView,
    build_server,
    lowlevel_server,
    retriever_from_config,
)

SERVER_NAME = "kaprag"
TOOL_NAMES = tuple(
    f"mcp__{SERVER_NAME}__{name}" for name in ("list_reports", "search_reports", "get_page")
)

# The RAG prompt's rules, with "the numbered sources" replaced by what the tools return.
_RAG_RULES = RAG_SYSTEM_PROMPT.split("Kurallar:\n", 1)[1]
_RAG_RULES = _RAG_RULES.split("\n2. ", 1)[1]  # rule 1 is about [n] markers: replaced below

SYSTEM_PROMPT = (
    "Sen Garanti BBVA, Akbank, İş Bankası ve Yapı Kredi'nin 2023-2025 faaliyet raporları "
    "üzerinde çalışan bir finansal analiz asistanısın. Raporlara yalnızca araçlarla "
    "erişirsin: `search_reports` (raporlarda arama), `get_page` (bir sayfanın tam metni), "
    "`list_reports` (rapor listesi). Soruyu YALNIZCA araçlarla bulduğun kaynaklara "
    'dayanarak cevapla; kendi bilgini kullanma. Aşağıdaki kurallarda "kaynaklar", '
    "araçlarla bulduğun metinlerdir.\n\n"
    "Arama:\n"
    "- Raporlar Türkçe; soru İngilizce olsa da Türkçe ara. Banka ve yıl belliyse "
    "`bank` ve `year` filtrelerini kullan.\n"
    "- Sonuçlar cevabı içermiyorsa sorguyu raporların diliyle yeniden yaz "
    '(ör. "net kâr" yerine "dönem net kârı") ve tekrar ara. Bir tablo ya da '
    "rakam parçada kesilmişse `get_page` ile sayfanın tamamını oku.\n"
    "- Raporun yılı, kapsadığı dönemdir: bir yılın rakamı için önce o yılın raporuna bak.\n\n"
    "Kurallar:\n"
    "1. Cevabı sorunun dilinde yaz. `citations` alanına yalnızca cevabını destekleyen "
    "sayfaları `{doc, page}` olarak yaz (`doc` araçların verdiği doc_id, `page` 1'den "
    "başlayan PDF sayfa numarası); incelediğin ama reddettiğin sayfaları yazma.\n"
    "2. " + _RAG_RULES
)


class AgentAnswer(BaseModel):
    """The agent's structured reply: `GeneratedAnswer` with page citations."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    value: str | None = None
    unit: str | None = None
    basis: Literal["konsolide", "solo"] | None = None
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    clarification: str | None = None


_NULLABLE_STRING = {"type": ["string", "null"]}
OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Sorunun dilinde cevap."},
        "value": {
            **_NULLABLE_STRING,
            "description": 'Sayısal cevapta sayı, kaynakta yazıldığı gibi (ör. "45,2").',
        },
        "unit": {
            **_NULLABLE_STRING,
            "description": 'Ölçek ifadesiyle birim (ör. "milyar TL", "bin TL", "%", "adet").',
        },
        "basis": {"type": ["string", "null"], "enum": ["konsolide", "solo", None]},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc": {"type": "string"},
                    "page": {"type": "integer", "minimum": 1},
                },
                "required": ["doc", "page"],
                "additionalProperties": False,
            },
        },
        "abstained": {"type": "boolean"},
        "clarification": {**_NULLABLE_STRING},
    },
    "required": [
        "answer",
        "value",
        "unit",
        "basis",
        "citations",
        "abstained",
        "clarification",
    ],
    "additionalProperties": False,
}


class RecordingTools:
    """A per-question view of the shared `ReportTools` that records what the tools
    returned, in call order (tools may run in parallel worker threads)."""

    def __init__(self, tools: ReportTools) -> None:
        self._tools = tools
        self.role = tools.role
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self._items: list[RetrievedItem] = []

    def list_reports(self, bank: str | None = None, year: int | None = None) -> list[ReportView]:
        return self._record("list_reports", {"bank": bank, "year": year}, self._tools.list_reports)

    def search_reports(
        self, query: str, k: int = 5, bank: str | None = None, year: int | None = None
    ) -> list[ChunkView]:
        args = {"query": query, "k": k, "bank": bank, "year": year}
        return self._record("search_reports", args, self._tools.search_reports)

    def get_page(self, doc_id: str, page: int) -> PageView:
        args = {"doc_id": doc_id, "page": page}
        return self._record("get_page", args, self._tools.get_page)

    def _record(self, name: str, args: dict[str, Any], fn: Callable[..., Any]) -> Any:
        try:
            result = fn(**args)
        except Exception as exc:
            with self._lock:
                self.calls.append({"tool": name, "args": args, "error": str(exc)})
            raise
        with self._lock:
            entry: dict[str, Any] = {"tool": name, "args": args}
            if isinstance(result, list):
                entry["returned"] = len(result)
            self.calls.append(entry)
            if name == "search_reports":
                self._items.extend(
                    RetrievedItem(
                        chunk_id=c.chunk_id,
                        doc=c.doc_id,
                        page_start=c.page_start,
                        page_end=c.page_end,
                        score=c.score,
                        text=c.text,
                    )
                    for c in result
                )
            elif name == "get_page":
                self._items.append(
                    RetrievedItem(
                        chunk_id=f"{result.doc_id}:page:{result.page}",
                        doc=result.doc_id,
                        page_start=result.page,
                        page_end=result.page,
                        score=0.0,
                        text=result.text,
                    )
                )
        return result

    def retrieved(self) -> list[RetrievedItem]:
        """Every returned chunk and page in call order, first occurrence kept."""
        with self._lock:
            seen: set[str] = set()
            items = []
            for item in self._items:
                if item.chunk_id not in seen:
                    seen.add(item.chunk_id)
                    items.append(item)
            return items

    def seen_pages(self) -> set[tuple[str, int]]:
        return {
            (item.doc, page)
            for item in self.retrieved()
            for page in range(item.page_start, item.page_end + 1)
        }


def build_agent_answer(
    raw: AgentAnswer, seen: set[tuple[str, int]]
) -> tuple[SystemAnswer, dict[str, Any]]:
    """Section 5 answer from the agent's reply, as `kaprag.rag.postprocess.build_answer`
    does for the RAG pipeline: an abstention or clarification carries no value and no
    citations; citations are de-duplicated and kept only for pages the agent saw."""
    clarification = (raw.clarification or "").strip() or None
    answering = not raw.abstained and clarification is None
    citations: list[Citation] = []
    unseen: list[dict[str, Any]] = []
    if answering:
        for c in dict.fromkeys((c.doc, c.page) for c in raw.citations):
            if c in seen:
                citations.append(Citation(doc=c[0], page=c[1]))
            else:
                unseen.append({"doc": c[0], "page": c[1]})
    error = None
    value = unit = None
    if answering:
        (value, unit), error = normalize_value(raw.value, raw.unit)
    answer = SystemAnswer(
        answer=raw.answer,
        value=value,
        unit=unit,
        basis=raw.basis,
        citations=citations,
        abstained=raw.abstained,
        clarification=clarification,
    )
    debug = {
        "unseen_citations": unseen,
        "raw_value": raw.value,
        "raw_unit": raw.unit,
        "normalization_error": error,
    }
    return answer, debug


class McpAgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    max_turns: int = Field(default=15, ge=2)
    retrieval_config: str = "rerank"  # configs/<name>.yaml whose retrieval stack the tools use
    role: str = "risk"


class AgentOutputError(ValueError):
    """The agent's structured output does not match `AgentAnswer`."""


class McpAgentPipeline:
    def __init__(
        self, config: McpAgentConfig, tools: ReportTools, llm: Callable[[], LLMClient]
    ) -> None:
        self.config = config
        self.tools = tools
        self.llm = llm

    async def run(
        self, question: str, *, tags: dict[str, Any], access_role: str | None = None
    ) -> PipelineOutput:
        if access_role is not None and access_role != self.tools.role:
            raise ValueError("the MCP agent's role is fixed by its config")
        recorder = RecordingTools(self.tools)
        request = AgentRequest(
            system=SYSTEM_PROMPT,
            prompt=f"Soru: {question}",
            model=self.config.model,
            mcp_servers={SERVER_NAME: lowlevel_server(build_server(recorder))},
            allowed_tools=TOOL_NAMES,
            max_turns=self.config.max_turns,
            output_schema=OUTPUT_SCHEMA,
        )
        result = await self.llm().run_agent(request, tags={**tags, "step": "agent"})
        try:
            raw = AgentAnswer.model_validate(result.response.structured)
        except ValidationError as exc:
            raise AgentOutputError(f"invalid agent output: {exc}") from exc
        answer, debug = build_agent_answer(raw, recorder.seen_pages())
        return PipelineOutput(
            answer=answer,
            retrieved=recorder.retrieved(),
            debug={
                "agent": {
                    "turns": result.response.turns,
                    "tool_calls": recorder.calls,
                    "searches": sum(c["tool"] == "search_reports" for c in recorder.calls),
                    "page_reads": sum(c["tool"] == "get_page" for c in recorder.calls),
                },
                **debug,
            },
        )

    async def aclose(self) -> None:
        self.tools.close()


def parse_mcp_agent_config(params: dict[str, Any]) -> McpAgentConfig:
    try:
        config = McpAgentConfig.model_validate(params)
    except ValidationError as exc:
        raise ValueError(f"invalid mcp_agent pipeline params: {exc}") from None
    effective_roles(config.role)  # refuse an unknown role before loading anything
    return config


@register_pipeline("mcp_agent")
def build(ctx: PipelineContext) -> McpAgentPipeline:
    """Harness factory. Loads the retrieval models once per run."""
    config = parse_mcp_agent_config(ctx.params)
    tools = ReportTools(
        config.role, retriever_factory=lambda: retriever_from_config(config.retrieval_config)
    )
    tools.load()
    return McpAgentPipeline(config, tools, ctx.llm)
