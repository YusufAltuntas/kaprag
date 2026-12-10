"""`claude_code` backend: the Claude subscription via the Claude Agent SDK.

A completion (`generate`) runs as an isolated single-turn request: no tools, a custom
system prompt (not the Claude Code preset), no filesystem settings or CLAUDE.md, no
MCP servers, and a working directory in the system temp folder (outside the repo).

An agent run (`run_agent`) is the same isolation with one difference: the model may
call the tools of the in-process MCP servers it is given, and only the allowed ones
(no built-in tool, `dontAsk` permission mode). It may take several turns and can end
in structured output.

`ANTHROPIC_API_KEY` is removed so usage is billed to the subscription.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import claude_agent_sdk
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    RateLimitEvent,
    ResultError,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
)

from kaprag.llm.types import (
    AgentRequest,
    AgentResponse,
    BackendError,
    BackendResponse,
    ToolCall,
    TransientBackendError,
    Usage,
)

QueryFn = Callable[..., AsyncIterator[Any]]

# Signals that mean "back off and try again" (see _is_transient).
_TRANSIENT_STATUSES = {429, 500, 502, 503, 504, 529}
_TRANSIENT_KINDS = {"rate_limit", "server_error"}

SCRUBBED_ENV_VARS = ("ANTHROPIC_API_KEY",)


def default_cwd() -> Path:
    path = Path(tempfile.gettempdir()) / "kaprag-claude-code"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class _Run:
    result: ResultMessage
    texts: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)


class ClaudeCodeBackend:
    name = "claude_code"

    def __init__(
        self,
        *,
        query_fn: QueryFn | None = None,
        cwd: Path | None = None,
        cli_path: str | Path | None = None,
    ) -> None:
        self._query_fn = query_fn or claude_agent_sdk.query
        self._cwd = cwd
        self._cli_path = cli_path

    def build_options(self, system: str, model: str) -> ClaudeAgentOptions:
        return ClaudeAgentOptions(
            system_prompt=system,
            model=model,
            tools=[],
            max_turns=1,
            setting_sources=[],
            strict_mcp_config=True,
            verbatim_prompts=True,
            cwd=self._cwd or default_cwd(),
            cli_path=self._cli_path,
        )

    def build_agent_options(self, request: AgentRequest) -> ClaudeAgentOptions:
        return ClaudeAgentOptions(
            system_prompt=request.system,
            model=request.model,
            tools=[],  # no built-in tool: only the MCP tools below
            allowed_tools=list(request.allowed_tools),
            permission_mode="dontAsk",  # anything not allowed is denied, never asked
            mcp_servers={
                name: {"type": "sdk", "name": name, "instance": server}
                for name, server in request.mcp_servers.items()
            },
            strict_mcp_config=True,
            max_turns=request.max_turns,
            setting_sources=[],
            verbatim_prompts=True,
            output_format=(
                {"type": "json_schema", "schema": request.output_schema}
                if request.output_schema is not None
                else None
            ),
            cwd=self._cwd or default_cwd(),
            cli_path=self._cli_path,
        )

    async def generate(self, system: str, user: str, model: str) -> BackendResponse:
        run = await self._run(user, self.build_options(system, model))
        result = run.result
        text = result.result if result.result is not None else "".join(run.texts)
        return BackendResponse(text=text, usage=Usage.from_mapping(result.usage))

    async def run_agent(self, request: AgentRequest) -> AgentResponse:
        run = await self._run(request.prompt, self.build_agent_options(request))
        result = run.result
        if request.output_schema is not None and result.structured_output is None:
            raise BackendError(
                f"Claude Code agent run ended without structured output "
                f"(subtype={result.subtype}, turns={result.num_turns})"
            )
        model_usage = _model_usage(result, request.model)
        total = Usage()
        for usage in model_usage.values():
            total = total + usage
        return AgentResponse(
            text=result.result if result.result is not None else "".join(run.texts),
            structured=result.structured_output,
            usage=total,
            model_usage=model_usage,
            turns=result.num_turns,
            tool_calls=tuple(run.tool_calls),
        )

    async def _run(self, prompt: str, options: ClaudeAgentOptions) -> _Run:
        # The SDK merges the parent environment into the CLI subprocess and offers
        # no way to drop a variable, so remove it from this process instead. In
        # claude_code mode the key must not be set at all (see CLAUDE.md).
        for var in SCRUBBED_ENV_VARS:
            os.environ.pop(var, None)

        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        error_kind: str | None = None
        limit_rejected = False
        result: ResultMessage | None = None
        try:
            async for message in self._query_fn(prompt=prompt, options=options):
                if isinstance(message, AssistantMessage):
                    if message.error:
                        error_kind = message.error
                    if message.parent_tool_use_id is None:
                        for block in message.content:
                            if isinstance(block, TextBlock):
                                texts.append(block.text)
                            elif isinstance(block, ToolUseBlock):
                                tool_calls.append(ToolCall(block.name, dict(block.input)))
                elif isinstance(message, RateLimitEvent):
                    limit_rejected = message.rate_limit_info.status == "rejected"
                elif isinstance(message, ResultMessage):
                    result = message
        except ResultError as exc:
            # The real SDK path for a failed run: the CLI emits an is_error
            # result, exits non-zero, and the SDK raises ResultError carrying it.
            detail = (
                f"subtype={exc.subtype} status={exc.api_error_status} "
                f"terminal_reason={exc.terminal_reason} error={error_kind} "
                f"limit_rejected={limit_rejected} errors={exc.errors} result={exc.result!r}"
            )
            if _is_transient(exc.api_error_status, exc.terminal_reason, error_kind, limit_rejected):
                raise TransientBackendError(f"Claude Code transient error: {detail}") from exc
            raise BackendError(f"Claude Code error: {detail}") from exc
        except ClaudeSDKError as exc:
            raise BackendError(f"Claude Agent SDK error: {exc}") from exc

        if result is None:
            raise BackendError("Claude Code returned no result message")
        if result.is_error or error_kind:
            # Defensive: an error result that did not end in ResultError.
            detail = (
                f"subtype={result.subtype} status={result.api_error_status} "
                f"terminal_reason={result.terminal_reason} error={error_kind} "
                f"limit_rejected={limit_rejected} errors={result.errors} "
                f"result={result.result!r}"
            )
            if _is_transient(
                result.api_error_status, result.terminal_reason, error_kind, limit_rejected
            ):
                raise TransientBackendError(f"Claude Code transient error: {detail}")
            raise BackendError(f"Claude Code error: {detail}")
        return _Run(result, texts, tool_calls)


def _model_usage(result: ResultMessage, model: str) -> dict[str, Usage]:
    """Token usage per model, summed over the run's turns. Falls back to the result's
    `usage` attributed to the requested model when the CLI reports no breakdown."""
    breakdown = result.model_usage or {}
    if not breakdown:
        return {model: Usage.from_mapping(result.usage)}
    return {
        name: Usage(
            input_tokens=int(u.get("inputTokens") or 0),
            output_tokens=int(u.get("outputTokens") or 0),
            cache_read_input_tokens=int(u.get("cacheReadInputTokens") or 0),
            cache_creation_input_tokens=int(u.get("cacheCreationInputTokens") or 0),
        )
        for name, u in breakdown.items()
    }


def _is_transient(
    status: int | None, terminal_reason: str | None, error_kind: str | None, limit_rejected: bool
) -> bool:
    """Classify a failed run as retryable.

    Transient: HTTP 429/5xx/529; an assistant error of `rate_limit` or
    `server_error`; a rate_limit_event with status `rejected` (subscription
    usage limit); or `terminal_reason == "api_error"` with no HTTP status
    (timeout / connection failure). Everything else (other 4xx, billing or
    authentication errors, max-turns, execution errors) is not retried.
    """
    if status in _TRANSIENT_STATUSES or error_kind in _TRANSIENT_KINDS or limit_rejected:
        return True
    return terminal_reason == "api_error" and status is None and error_kind is None
