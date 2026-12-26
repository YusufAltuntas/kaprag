"""The analyst (kaprag.agent.a2a_analyst) asking a kaprag A2A server over real HTTP. Only
the two models and the search are fakes: no GPU, database or LLM."""

import asyncio
import json
import socket
import subprocess
import sys

import pytest
from a2a.types import GetTaskRequest, TaskState
from a2a_fakes import (
    AKBANK,
    BROKEN,
    GARANTI,
    MISSING,
    VAGUE,
    FakeAgentModel,
    serve_kaprag,
    with_client,
)

from kaprag.agent.a2a_analyst import (
    Analyst,
    Calculation,
    Composed,
    DiscoveryError,
    Plan,
    SubAnswer,
    describe,
    drop_unknown_markers,
)
from kaprag.llm import LLMResult, Usage


@pytest.fixture
def model():
    return FakeAgentModel()


@pytest.fixture
def url(tmp_dir, model):
    with serve_kaprag(tmp_dir, model) as base_url:
        yield base_url


class FakeAnalystModel:
    """Plays the analyst's model: returns the scripted plan, then the composed text."""

    def __init__(self, plan, composed="tamam"):
        self.plan, self.composed = plan, composed
        self.prompts = {}

    async def complete(self, system, user, model, schema=None, *, tags=None):
        self.prompts[tags["step"]] = user
        parsed = self.plan if schema is Plan else Composed(answer=self.composed)
        return LLMResult(text="", parsed=parsed, usage=Usage(), latency_ms=1.0, cached=False)


def analyse(url, llm, question="soru", **kwargs):
    async def go():
        analyst = Analyst(url, llm, **kwargs)
        try:
            return await analyst.ask(question)
        finally:
            await analyst.aclose()

    return asyncio.run(go())


def test_analyst_splits_asks_calculates_and_keeps_the_sources(url, model):
    llm = FakeAnalystModel(
        Plan(
            questions=[GARANTI, AKBANK],
            calculations=[
                Calculation(kind="max", operands=[1, 2]),
                Calculation(kind="difference", operands=[1, 2]),
            ],
        ),
        "Garanti BBVA 92.175 [1], Akbank 42.366 [2], uydurma [7].",
    )
    log = []
    result = analyse(url, llm, "Hangisi yüksek?", on_message=lambda k, p: log.append((k, p)))

    assert sorted(model.prompts) == sorted([GARANTI, AKBANK])
    assert [(s.doc, s.page) for s in result.sources] == [("garanti-2024", 60), ("akbank-2024", 47)]
    assert result.answer == "Garanti BBVA 92.175 [1], Akbank 42.366 [2], uydurma."
    assert result.calculations == [
        "En büyük (alt soru 1, alt soru 2): alt soru 1 (92.175.000.000 TL)",
        "alt soru 1 - alt soru 2 farkı: 49.809.000.000 TL",
    ]
    assert len({s.task_id for s in result.sub_answers}) == 2  # one task per sub-question
    # The plan is made from the card, the answer from sub-answers and code's results.
    assert "Answer a bank annual report question" in llm.prompts["a2a_plan"]
    assert "49.809.000.000 TL" in llm.prompts["a2a_compose"]
    assert "Kaynaklar: [2]" in llm.prompts["a2a_compose"]
    kinds = [k for k, _ in log]
    assert kinds[0] == "received agent card"
    assert kinds.count("sent message") == 2
    json.dumps(log)  # every logged message is plain JSON


def test_analyst_reports_missing_and_failed_parts_and_keeps_the_rest(url):
    llm = FakeAnalystModel(
        Plan(
            questions=[AKBANK, MISSING, BROKEN],
            calculations=[Calculation(kind="difference", operands=[1, 2])],
        )
    )
    result = analyse(url, llm)
    assert [s.status for s in result.sub_answers] == ["answered", "not_in_reports", "failed"]
    assert result.calculations == [
        "alt soru 1 - alt soru 2 farkı: hesaplanamadı, sayısı olmayan: alt soru 2"
    ]
    assert [(s.doc, s.page) for s in result.sources] == [("akbank-2024", 47)]
    prompt = llm.prompts["a2a_compose"]
    assert "Durum: raporlarda yok" in prompt
    assert "Durum: hata, cevaplanmadı" in prompt


def test_analyst_passes_a_clarification_to_the_person_and_continues_the_task(url):
    asked = []

    async def person(question, clarification):
        asked.append((question, clarification))
        return "bilmem" if len(asked) == 1 else "2024"

    log = []
    result = analyse(
        url,
        FakeAnalystModel(Plan(questions=[VAGUE])),
        on_input_required=person,
        on_message=lambda kind, payload: log.append(payload) if kind == "sent message" else None,
    )
    assert asked == [(VAGUE, "Hangi yılı soruyorsunuz?")] * 2
    first, *replies = log
    assert "taskId" not in first
    assert [r["taskId"] for r in replies] == [result.sub_answers[0].task_id] * 2
    assert result.sub_answers[0].status == "answered"
    assert result.sub_answers[0].value == 42_366_000_000


def test_analyst_without_a_reply_cancels_the_task_instead_of_guessing(url):
    result = analyse(url, FakeAnalystModel(Plan(questions=[VAGUE])))
    (sub,) = result.sub_answers
    assert (sub.status, sub.text, sub.sources) == ("needs_input", "Hangi yılı soruyorsunuz?", [])
    task = with_client(url, lambda client: client.get_task(GetTaskRequest(id=sub.task_id)))
    assert task.status.state == TaskState.TASK_STATE_CANCELED


def test_analyst_without_an_agent_at_the_url_says_so():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]  # free again once the socket closes
    with pytest.raises(DiscoveryError, match="no A2A agent"):
        analyse(f"http://127.0.0.1:{port}", FakeAnalystModel(None))


def test_mixed_bases_are_not_compared():
    subs = [
        SubAnswer(question="a", status="answered", text="", value=1, unit="TL", basis="konsolide"),
        SubAnswer(question="b", status="answered", text="", value=2, unit="TL", basis="solo"),
    ]
    text = describe(Calculation(kind="difference", operands=[1, 2]), subs)
    assert "esasları uyuşmuyor" in text


@pytest.mark.parametrize(
    "calculation",
    [{"kind": "difference", "operands": [1, 3]}, {"kind": "ratio", "operands": [1, 2, 1]}],
)
def test_plan_refuses_impossible_calculations(calculation):
    with pytest.raises(ValueError):
        Plan.model_validate({"questions": ["a", "b"], "calculations": [calculation]})


def test_drop_unknown_markers():
    assert drop_unknown_markers("a [1][2] b [3] c [0].", 2) == "a [1][2] b c."


def test_analyst_does_not_load_the_report_side_of_kaprag():
    code = (
        "import sys, kaprag.agent.a2a_analyst\n"
        "bad = ('kaprag.serve', 'kaprag.rag', 'kaprag.index', 'kaprag.retrieval', 'psycopg')\n"
        "print([m for m in sys.modules if m.startswith(bad)])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
