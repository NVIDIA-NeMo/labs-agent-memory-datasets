# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit conversations and shared candidate recovery."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from inspect import isawaitable

from data_designer.config import RunConfig
from data_designer.config.errors import InvalidConfigError
from data_designer.config.utils.io_helpers import serialize_data
from data_designer.engine.models.errors import (
    ModelGenerationValidationFailureError,
    acatch_llm_exceptions,
    handle_llm_exceptions,
)
from data_designer.engine.models.facade import _build_generation_validation_error
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.engine.models.utils import (
    ChatMessage,
    classify_generation_truncation_reason,
)
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

type Trace = list[ChatMessage]


class Conversation(BaseModel):
    """Retain one model/schema conversation across explicit structured calls.

    Messages contain user, assistant, and tool turns. The current system header
    is supplied separately. Checkpoints copy message references; turns are not
    mutated. Start with empty messages. After a response, provide feedback or
    change the user request before calling again. Only one call can be active.
    """

    model_config = ConfigDict(extra="forbid")

    messages: Trace = Field(default_factory=list)
    _prompt: str | None = PrivateAttr(default=None)
    _binding: tuple[str, str, str | None] | None = PrivateAttr(default=None)
    _tool_turns: int = PrivateAttr(default=0)
    _checkpoint: tuple[Trace, str | None, int] | None = PrivateAttr(default=None)
    _active: bool = PrivateAttr(default=False)

    def _prepare(self, *, prompt, request_prompt, feedback, binding):
        if self._active:
            raise InvalidConfigError(
                "Concurrent calls must use separate Conversation objects."
            )
        if self._binding is not None and binding != self._binding:
            raise InvalidConfigError(
                "A Conversation must use one model, schema, and tool configuration."
            )
        if self.messages and self._prompt is None:
            raise InvalidConfigError(
                "A new Conversation must start with an empty message history."
            )

        if not self.messages:
            # Initialize the conversation with the prompt.
            text = prompt
        elif request_prompt != self._prompt:
            # The prompt has changed, include the new prompt alongside the feedback.
            text = request_prompt
        else:
            # The prompt has not changed, include only the feedback.
            text = ""
        text = "\n\n".join(part for part in (text, feedback) if part)
        if not text and self.messages and self.messages[-1].role == "assistant":
            raise InvalidConfigError(
                "The conversation already contains a response to this request. "
                "Provide feedback, change the request, or use a new Conversation."
            )

        self._binding = binding
        if self._checkpoint is None:
            self._checkpoint = (
                [*self.messages, ChatMessage.as_user(prompt)],
                request_prompt,
                self._tool_turns,
            )
        if text:
            self.messages.append(ChatMessage.as_user(text))
        self._prompt = request_prompt
        self._active = True

    def _save_checkpoint(self):
        self._checkpoint = (list(self.messages), self._prompt, self._tool_turns)

    def _restart(self):
        if self._active:
            raise InvalidConfigError(
                "Cannot restart a conversation with an active call."
            )
        if self._checkpoint is not None:
            messages, self._prompt, self._tool_turns = self._checkpoint
            self.messages = list(messages)


class TruncatedGenerationError(ModelGenerationValidationFailureError):
    """A failed parse with confirmed truncation must not consume repair attempts."""


def _validation_details(error):
    if isinstance(error, ValidationError):
        return serialize_data(
            [
                {"loc": entry["loc"], "msg": entry["msg"]}
                for entry in error.errors(
                    include_url=False, include_context=False, include_input=False
                )
            ]
        )
    return getattr(error, "detail", None) or str(error)


def _validation_failure(error):
    if isinstance(error, ModelGenerationValidationFailureError):
        return error
    detail = _validation_details(error)
    return ModelGenerationValidationFailureError(
        "Generated candidate failed validation:\n" + detail,
        detail=detail,
        failure_kind="schema_validation"
        if isinstance(error, ValueError)
        else "parse_error",
    )


async def _run_feedback_loop[TraceT: Trace | dict[str, Trace]](
    *,
    generate: Callable[[str], Awaitable[tuple[BaseModel, TraceT]]],
    judge: Callable[[BaseModel, TraceT], Awaitable[str]],
    run_config: RunConfig,
    conversations: Mapping[str, Conversation],
    feedback: str = "",
) -> tuple[BaseModel, TraceT, int]:
    """Return the last valid candidate, its traces, and the attempt count.

    ``generate(feedback)`` performs one complete candidate attempt, including
    recipe validation and optional finalization. It returns a Pydantic model
    and a single trace or named traces. ParserException, ValidationError, and
    ModelGenerationValidationFailureError trigger repair; TruncatedGenerationError
    and other exceptions propagate immediately.

    ``judge(candidate, traces)`` runs only after generation succeeds. It returns
    an empty string to accept or feedback text to request a correction. Judge
    exceptions and invalid callback results propagate without repair.

    The loop supplies combined judge/validation feedback and owns the configured
    correction/restart budget. Restarts restore the supplied conversations and
    clear feedback. Validation exhaustion raises; judge exhaustion returns the
    last valid candidate with its traces. The attempt count includes validation
    failures.
    """
    attempts = 0
    for restart in range(run_config.max_conversation_restarts + 1):
        judge_feedback = ""
        validation_feedback = feedback if restart == 0 else ""
        for correction in range(run_config.max_conversation_correction_steps + 1):
            attempts += 1
            exhausted = (
                restart == run_config.max_conversation_restarts
                and correction == run_config.max_conversation_correction_steps
            )
            try:
                result = generate(judge_feedback + validation_feedback)
                if not isawaitable(result):
                    raise TypeError("generation_function must return an awaitable.")
                result = await result
                if (
                    not isinstance(result, tuple)
                    or len(result) != 2
                    or not isinstance(result[0], BaseModel)
                ):
                    raise TypeError(
                        "A generation function must return (Pydantic model, trace)."
                    )
                candidate, traces = result
            except TruncatedGenerationError:
                raise
            except (
                ParserException,
                ValidationError,
                ModelGenerationValidationFailureError,
            ) as error:
                if exhausted:
                    failure = _validation_failure(error)
                    if failure is error:
                        raise
                    raise failure from error
                validation_feedback = (
                    "\n\nRevise the previous candidate to fix these validation errors.\n"
                    f"Validation feedback:\n{_validation_details(error)}"
                )
                continue
            validation_feedback = ""
            # Judge/configuration failures are outside the candidate repair boundary.
            judge_feedback = await judge(candidate, traces)
            if not isinstance(judge_feedback, str):
                raise TypeError("judge must return feedback text or an empty string.")
            if not judge_feedback or exhausted:
                return candidate, traces, attempts
        if restart < run_config.max_conversation_restarts:
            for conversation in conversations.values():
                conversation._restart()
    raise AssertionError("RunConfig must permit at least one candidate attempt.")


def _parse_response(model, recipe, response):
    try:
        return recipe.parse((response.message.content or "").strip())
    except ParserException as error:
        reason = classify_generation_truncation_reason(response)
        failure = _build_generation_validation_error(
            "Unsuccessful generation attempt.", error, truncation_reason=reason
        )
        if reason is not None:
            try:
                handle_llm_exceptions(
                    failure, model.model_name, model.model_provider_name
                )
            except ModelGenerationValidationFailureError as native:
                raise TruncatedGenerationError(
                    str(native), detail=native.detail, failure_kind=native.failure_kind
                ) from None
        raise failure from error


@acatch_llm_exceptions
async def _complete_and_parse(
    model,
    *,
    conversation,
    prompt,
    request_prompt,
    system_prompt,
    feedback,
    recipe,
    tool_alias,
):
    """Execute native completion/tool calls and parse with completion metadata."""
    conversation._prepare(
        prompt=prompt,
        request_prompt=request_prompt,
        feedback=feedback,
        binding=(model.model_alias, recipe.schema, tool_alias),
    )
    header = [ChatMessage.as_system(system_prompt)] if system_prompt else []
    total_calls = 0
    starting_turns = conversation._tool_turns
    mcp = None
    try:
        mcp = model._get_mcp_facade(tool_alias)
        schemas = (
            await asyncio.to_thread(mcp.get_tool_schemas) if mcp is not None else None
        )
        while True:
            options = {"tools": schemas} if schemas is not None else {}
            response = await model.acompletion(
                [*header, *conversation.messages],
                allow_multiple_choices=False,
                **options,
            )
            if mcp is not None and mcp.has_tool_calls(response):
                conversation._tool_turns += 1
                total_calls += mcp.get_tool_call_count(response)
                if conversation._tool_turns > mcp.max_tool_call_turns:
                    turns = mcp.refuse_completion_response(response)
                else:
                    turns = await asyncio.to_thread(
                        mcp.process_completion_response, response
                    )
                conversation.messages.extend(turns)
                conversation._save_checkpoint()
                continue
            conversation.messages.append(
                ChatMessage.as_assistant(
                    (response.message.content or "").strip(),
                    reasoning_content=response.message.reasoning_content or None,
                )
            )
            value = _parse_response(model, recipe, response)
            return value, [*header, *conversation.messages]
    finally:
        conversation._active = False
        if mcp is not None:
            model.usage_stats.tool_usage.extend(
                tool_calls=total_calls,
                tool_call_turns=conversation._tool_turns - starting_turns,
            )
