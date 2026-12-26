"""The MCP agent as an A2A (Agent2Agent) agent: other agents send it questions.

MCP gives an agent tools; A2A gives an agent other agents. Here the caller does not see
`search_reports` or `get_page`: it reads the Agent Card, sends one question in plain
language and gets a finished, cited answer. The answering is `McpAgentPipeline`
unchanged; this module only translates between it and the protocol.

    GET  /.well-known/agent-card.json   who this agent is and what it can be asked
    POST /a2a                           JSON-RPC 2.0 binding of protocol version 1.0

One question is one task, submitted -> working -> one of:

| pipeline outcome          | task state     | carried by                              |
|---------------------------|----------------|-----------------------------------------|
| answer                    | completed      | artifact: text + `SystemAnswer` as data |
| abstained (not in reports)| completed      | the same artifact, `abstained: true`    |
| clarification question    | input-required | status message: the question            |
| exception                 | failed         | status message: the error type only     |
| empty or too long question| rejected       | status message: why                     |

- An abstention is *completed*, not failed or rejected: the agent did the work, and "the
  reports do not contain this" is its result. `failed` would invite a retry that cannot
  help, and `rejected` means the agent decided not to do the task.
- A clarification is *input-required*, the protocol's interrupted (not final) state: the
  caller answers with a message carrying the same task id and the task goes on. The
  pipeline answers single questions, so the follow-up runs it again on the original
  question plus the clarification exchange (`conversation`).

Access: as in the MCP server, the SIMULATED role is fixed when the server starts (it is
the pipeline's). Nothing in a request, metadata included, is read as a role.

There is no authentication and the card declares none; `scripts/serve_a2a.py` listens on
127.0.0.1 only. Tasks live in memory and are lost when the server stops.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from a2a.helpers import get_message_text, new_data_part, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Message,
    Role,
    Task,
    TaskState,
    TaskStatus,
)
from starlette.applications import Starlette

from kaprag.agent.mcp_agent import McpAgentPipeline
from kaprag.corpus import BANK_NAMES
from kaprag.serve.service import MAX_QUESTION_CHARS

log = logging.getLogger(__name__)

RPC_PATH = "/a2a"
PROTOCOL_VERSION = "1.0"
SKILL_ID = "answer-bank-report-question"
ARTIFACT_NAME = "answer"
TEXT = "text/plain"
JSON = "application/json"


def agent_card(base_url: str, role: str) -> AgentCard:
    """The public description a client discovers the agent by."""
    banks = ", ".join(BANK_NAMES.values())
    return AgentCard(
        name="kaprag",
        description=(
            f"Answers questions about the 2023-2025 annual reports of four Turkish banks "
            f"({banks}) from the reports only, citing document and PDF page. Runs with the "
            f"simulated access role '{role}', fixed by the server."
        ),
        version="0.1.0",
        supported_interfaces=[
            AgentInterface(
                url=base_url.rstrip("/") + RPC_PATH,
                protocol_binding="JSONRPC",
                protocol_version=PROTOCOL_VERSION,
            )
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=[TEXT],
        default_output_modes=[TEXT, JSON],
        skills=[
            AgentSkill(
                id=SKILL_ID,
                name="Answer a bank annual report question",
                description=(
                    "One self-contained question (Turkish or English) naming the bank and the "
                    "year. The 'answer' artifact has the answer as text and as JSON: value, "
                    "unit, basis (konsolide/solo), citations [{doc, page}] and abstained "
                    "(true when the reports do not contain the answer). If the bank or year "
                    "is missing, the task becomes input-required and asks for it."
                ),
                tags=["banking", "annual-reports", "turkish", "citations"],
                examples=[
                    "Akbank'ın 2024 yılı konsolide net dönem kârı ne kadardır?",
                    "Garanti BBVA'nın 2023 sonunda kaç şubesi vardı?",
                ],
            )
        ],
    )


def conversation(task: Task | None, message: Message) -> str:
    """The question to run: the message's text, or for a task that was waiting for input
    the original question followed by each clarification and its answer."""
    text = get_message_text(message).strip()
    if task is None:
        return text
    turns = [*task.history]
    if task.status.HasField("message"):
        turns.append(task.status.message)
    turns.append(message)
    lines, seen = [], set()
    for turn in turns:  # the store may already hold the current messages in its history
        if turn.message_id in seen:
            continue
        seen.add(turn.message_id)
        turn_text = get_message_text(turn).strip()
        if turn.role == Role.ROLE_AGENT:
            lines.append(f"Netleştirme sorusu: {turn_text}")
        else:
            lines.append(f"Netleştirme cevabı: {turn_text}" if lines else turn_text)
    return "\n".join(lines)


class KapragExecutor(AgentExecutor):
    """Runs one question through the pipeline and reports it as task events."""

    def __init__(self, pipeline: McpAgentPipeline) -> None:
        self.pipeline = pipeline

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task, message = context.current_task, context.message
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        def say(text: str) -> Message:
            return updater.new_agent_message([new_text_part(text, media_type=TEXT)])

        if task is None:
            await event_queue.enqueue_event(
                Task(
                    id=context.task_id,
                    context_id=context.context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[message],
                )
            )
        question = conversation(task, message)
        if not get_message_text(message).strip():
            await updater.reject(say("Soru boş."))
            return
        if len(question) > MAX_QUESTION_CHARS:
            await updater.reject(say(f"Soru {MAX_QUESTION_CHARS} karakterden uzun."))
            return

        await updater.start_work()
        try:
            tags = {"task_id": context.task_id, "context_id": context.context_id}
            answer = (await self.pipeline.run(question, tags=tags)).answer
        except Exception as exc:  # the caller learns the type; the details stay in the log
            log.exception("task %s failed", context.task_id)
            await updater.failed(say(f"Cevap üretilemedi ({type(exc).__name__})."))
            return
        if answer.clarification:
            await updater.requires_input(say(answer.clarification))
            return
        await updater.add_artifact(
            [
                new_text_part(answer.answer, media_type=TEXT),
                new_data_part(answer.model_dump(mode="json"), media_type=JSON),
            ],
            name=ARTIFACT_NAME,
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Report the cancellation; the SDK then cancels a still running `execute`."""
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def build_app(pipeline: McpAgentPipeline, base_url: str) -> Starlette:
    """The ASGI app. Shutting it down drains running tasks and closes the pipeline."""
    card = agent_card(base_url, pipeline.tools.role)
    handler = DefaultRequestHandler(
        agent_executor=KapragExecutor(pipeline),
        task_store=InMemoryTaskStore(),
        agent_card=card,
        validate_input_modes=True,
    )

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        yield
        await handler.aclose()
        await pipeline.aclose()

    return Starlette(
        routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, RPC_PATH)],
        lifespan=lifespan,
    )
