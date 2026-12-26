"""The A2A server (kaprag.serve.a2a_server) over real HTTP, called with the SDK's client.
Only the model and the search are fakes: no GPU, database or LLM."""

import httpx
import pytest
from a2a.helpers import get_data_parts, get_message_text, new_data_message, new_text_message
from a2a.types import CancelTaskRequest, GetTaskRequest, Role, SendMessageRequest, TaskState
from a2a.utils.errors import A2AError, ContentTypeNotSupportedError
from a2a_fakes import (
    AKBANK,
    BROKEN,
    MISSING,
    SLOW,
    VAGUE,
    FakeAgentModel,
    serve_kaprag,
    with_client,
)

from kaprag.serve.a2a_server import RPC_PATH, SKILL_ID
from kaprag.serve.service import MAX_QUESTION_CHARS


@pytest.fixture
def model():
    return FakeAgentModel()


@pytest.fixture
def url(tmp_dir, model):
    with serve_kaprag(tmp_dir, model) as base_url:
        yield base_url


async def send(client, message):
    """The events of one message and the stored task afterwards."""
    events = [e async for e in client.send_message(SendMessageRequest(message=message))]
    task_id = events[0].task.id or events[0].status_update.task_id
    return events, await client.get_task(GetTaskRequest(id=task_id))


def user_message(text, **ids):
    return new_text_message(text, media_type="text/plain", role=Role.ROLE_USER, **ids)


def ask(url, text):
    return with_client(url, lambda client: send(client, user_message(text)))


def states(events):
    found = []
    for e in events:
        if e.HasField("task"):
            found.append(e.task.status.state)
        elif e.HasField("status_update"):
            found.append(e.status_update.status.state)
    return [TaskState.Name(s).removeprefix("TASK_STATE_") for s in found]


def test_agent_card_describes_the_skill_and_where_to_send_messages(url):
    card = httpx.get(f"{url}/.well-known/agent-card.json").json()
    assert card["name"] == "kaprag"
    assert card["supportedInterfaces"] == [
        {"url": url + RPC_PATH, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
    ]
    assert card["capabilities"]["streaming"] is True
    assert [s["id"] for s in card["skills"]] == [SKILL_ID]
    assert "securitySchemes" not in card  # no authentication, and the card says so
    assert "'public'" in card["description"]


def test_question_completes_with_the_answer_schema_as_artifact(url):
    events, task = ask(url, AKBANK)
    assert states(events) == ["SUBMITTED", "WORKING", "COMPLETED"]
    (artifact,) = task.artifacts
    assert artifact.parts[0].text == "42.366 milyon TL"
    (data,) = get_data_parts(artifact.parts)
    assert data == {
        "answer": "42.366 milyon TL",
        "value": 42_366_000_000,
        "unit": "TL",
        "basis": "konsolide",
        "citations": [{"doc": "akbank-2024", "page": 47}],  # page 999 was never seen
        "abstained": False,
        "clarification": None,
    }


def test_unanswerable_question_is_a_completed_task_marked_abstained(url):
    events, task = ask(url, MISSING)
    assert states(events)[-1] == "COMPLETED"
    (data,) = get_data_parts(task.artifacts[0].parts)
    assert (data["abstained"], data["citations"], data["value"]) == (True, [], None)


def test_ambiguous_question_waits_for_input_and_the_reply_continues_the_task(url, model):
    async def go(client):
        events, task = await send(client, user_message(VAGUE))
        assert states(events) == ["SUBMITTED", "WORKING", "INPUT_REQUIRED"]
        assert get_message_text(task.status.message) == "Hangi yılı soruyorsunuz?"
        assert not task.artifacts
        follow_up = user_message("2024", task_id=task.id, context_id=task.context_id)
        events, done = await send(client, follow_up)
        assert done.id == task.id
        assert states(events)[-2:] == ["WORKING", "COMPLETED"]
        assert len(done.artifacts) == 1

    with_client(url, go)
    assert model.prompts[-1] == (
        f"{VAGUE}\nNetleştirme sorusu: Hangi yılı soruyorsunuz?\nNetleştirme cevabı: 2024"
    )


def test_pipeline_error_fails_the_task_without_leaking_details(url):
    events, task = ask(url, BROKEN)
    assert states(events)[-1] == "FAILED"
    assert get_message_text(task.status.message) == "Cevap üretilemedi (LLMCallError)."
    assert "secret" not in str(task)


@pytest.mark.parametrize("text", ["   ", "x" * (MAX_QUESTION_CHARS + 1)])
def test_unusable_question_is_rejected_before_the_model_runs(url, model, text):
    events, _ = ask(url, text)
    assert states(events)[-1] == "REJECTED"
    assert model.prompts == []


def test_a_data_message_is_refused_as_unsupported_input(url):
    message = new_data_message({"q": AKBANK}, media_type="application/json", role=Role.ROLE_USER)
    with pytest.raises(ContentTypeNotSupportedError):
        with_client(url, lambda client: send(client, message))


def test_a_role_in_the_request_is_not_read(url):
    message = user_message(AKBANK)
    message.metadata.update({"role": "risk", "access_role": "risk"})
    _, task = with_client(url, lambda client: send(client, message))
    # A role passed on to the pipeline would raise: "the MCP agent's role is fixed".
    assert task.status.state == TaskState.TASK_STATE_COMPLETED


def test_a_running_task_can_be_cancelled(url):
    async def go(client):
        async for event in client.send_message(SendMessageRequest(message=user_message(SLOW))):
            if event.HasField("status_update"):
                task_id = event.status_update.task_id
                break
        return await client.cancel_task(CancelTaskRequest(id=task_id))

    assert with_client(url, go).status.state == TaskState.TASK_STATE_CANCELED


def test_a_finished_task_accepts_no_more_messages(url):
    async def go(client):
        _, task = await send(client, user_message(AKBANK))
        with pytest.raises(A2AError):
            await send(client, user_message("devam", task_id=task.id))

    with_client(url, go)
