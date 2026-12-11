# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior checks for native conversation refinement and row-scoped child calls."""

import asyncio
import json
from collections import Counter
from unittest.mock import create_autospec

import data_designer.config as dd
import pytest
from data_designer.config.errors import InvalidConfigError
from data_designer.engine.mcp.facade import MCPFacade
from data_designer.engine.mcp.registry import (
    MCPRegistry,
    MCPToolDefinition,
    MCPToolResult,
)
from data_designer.engine.model_provider import (
    MCPProviderRegistry,
    ModelProviderRegistry,
)
from data_designer.engine.models.clients.base import ModelClient
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionResponse,
    ToolCall,
)
from data_designer.engine.models.errors import ModelGenerationValidationFailureError
from data_designer.engine.models.facade import ModelFacade
from data_designer.engine.secret_resolver import PlaintextResolver
from nemo_memory_datasets.generators import (
    Conversation,
    CustomColumnWithFeedback,
    JudgeFeedback,
    LLMStructuredColumnWithFeedback,
    TruncatedGenerationError,
    generate_structured,
)
from pydantic import BaseModel


class State(BaseModel):
    value: str


def facade(responses=(), *, mcp_registry=None):
    client = create_autospec(ModelClient, instance=True, spec_set=True)
    client.acompletion.side_effect = [
        response
        if isinstance(response, ChatCompletionResponse)
        else ChatCompletionResponse(message=AssistantMessage(content=response))
        for response in responses
    ]
    model = ModelFacade(
        model_config=dd.ModelConfig(alias="writer", model="writer", provider="test"),
        model_provider_registry=ModelProviderRegistry(
            providers=[
                dd.ModelProvider(
                    name="test", endpoint="http://localhost", provider_type="openai"
                )
            ]
        ),
        client=client,
        mcp_registry=mcp_registry,
    )
    return model, client


def run(column, models=None):
    return asyncio.run(
        column.generator_function({}, column.generator_params, models or {})
    )


def text(message):
    return "".join(block["text"] for block in message["content"])


def judge_feedback():
    return JudgeFeedback(
        column=dd.LLMJudgeColumnConfig(
            name="quality",
            model_alias="judge",
            prompt="Judge {{ result }}.",
            scores=[
                dd.Score(
                    name="pass", description="Complete", options={0: "No", 1: "Yes"}
                )
            ],
        ),
        min_scores={"pass": 1},
    )


def test_validation_and_judge_feedback_append_to_the_conversation():
    writer, client = facade(["{}", '{"value":"draft"}', '{"value":"ready"}'])
    judge, _ = facade(
        [
            '{"pass":{"score":0,"reasoning":"Complete the repair."}}',
            '{"pass":{"score":1,"reasoning":"Complete."}}',
        ]
    )
    column = LLMStructuredColumnWithFeedback(
        name="result",
        generation_schema=State,
        model_alias="writer",
        prompt="Generate state.",
        judges=[judge_feedback()],
        with_trace=dd.TraceType.ALL_MESSAGES,
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
    )
    row = run(column, {"writer": writer, "judge": judge})
    requests = [call.args[0].messages for call in client.acompletion.call_args_list]
    assert [[message["role"] for message in request] for request in requests] == [
        ["user"],
        ["user", "assistant", "user"],
        ["user", "assistant", "user", "assistant", "user"],
    ]
    assert text(requests[1][1]) == "{}"
    assert text(requests[2][3]) == '{"value":"draft"}'
    assert "Complete the repair." in text(requests[2][4])
    assert row["result__attempts"] == 3
    assert [message["role"] for message in row["result__trace"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_child_finalization_and_judging_share_the_custom_budget():
    writer, client = facade(['{"value":"ready"}'] * 3)
    judge, _ = facade(
        [
            '{"pass":{"score":0,"reasoning":"Finish the repair."}}',
            '{"pass":{"score":1,"reasoning":"Pass."}}',
        ]
    )
    finalized = []

    async def finalize(value, context):
        finalized.append(value)
        if len(finalized) == 1:
            raise ValueError("State is invalid.")
        return value

    async def generate(row, models, feedback, *, conversations):
        return await generate_structured(
            row=row,
            models=models,
            model_alias="writer",
            prompt="Generate state.",
            generation_schema=State,
            finalizer=finalize,
            conversation=conversations["state"],
            feedback=feedback,
        )

    row = run(
        CustomColumnWithFeedback(
            name="result",
            generation_function=generate,
            model_aliases=["writer"],
            with_conversations=True,
            with_trace=dd.TraceType.ALL_MESSAGES,
            judges=[judge_feedback()],
            run_config=dd.RunConfig(
                max_conversation_restarts=0, max_conversation_correction_steps=2
            ),
        ),
        {"writer": writer, "judge": judge},
    )
    assert row["result"] == {"value": "ready"}
    assert (
        row["result__attempts"] == client.acompletion.call_count == len(finalized) == 3
    )
    trace = row["result__trace"]
    assert "State is invalid." in text(trace[2])
    assert "Finish the repair." in text(trace[4])


@pytest.mark.parametrize("restart", [False, True])
def test_native_mcp_turns_are_preserved_during_judge_refinement(restart, monkeypatch):
    provider = dd.MCPProvider(name="incidents", endpoint="http://localhost/mcp")
    calls = []

    def list_tools(provider, *, timeout_sec=None):
        return [MCPToolDefinition("lookup", "Find an incident.", {"type": "object"})]

    def call_tools(requests, *, timeout_sec=None):
        calls.extend(requests)
        return [MCPToolResult(content="Found the incident.") for _ in requests]

    # Keep native tool processing real; replace only calls to the external server.
    # Offline MCP discovery boundary: provide deterministic tool specifications while exercising the real environment generation pipeline.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr("data_designer.engine.mcp.io.list_tools", list_tools)
    # Offline MCP discovery boundary: provide deterministic tool specifications while exercising the real environment generation pipeline.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr("data_designer.engine.mcp.io.call_tools", call_tools)
    registry = MCPRegistry(
        secret_resolver=PlaintextResolver(),
        mcp_provider_registry=MCPProviderRegistry(providers=[provider]),
        mcp_facade_factory=MCPFacade,
        tool_configs=[dd.ToolConfig(tool_alias="tools", providers=[provider.name])],
    )
    tool = ToolCall(id="lookup-1", name="lookup", arguments_json="{}")
    writer, client = facade(
        [
            ChatCompletionResponse(message=AssistantMessage(tool_calls=[tool])),
            '{"value":"draft"}',
            '{"value":"ready"}',
        ],
        mcp_registry=registry,
    )
    judge, _ = facade(
        [
            '{"pass":{"score":0,"reasoning":"Repair the response."}}',
            '{"pass":{"score":1,"reasoning":"Pass."}}',
        ]
    )

    async def generate(row, models, feedback, *, conversations):
        return await generate_structured(
            row=row,
            models=models,
            model_alias="writer",
            prompt="Generate state.",
            generation_schema=State,
            tool_alias="tools",
            feedback=feedback,
            conversation=conversations["state"],
        )

    column = CustomColumnWithFeedback(
        name="result",
        generation_function=generate,
        model_aliases=["writer"],
        with_conversations=True,
        judges=[judge_feedback()],
        with_trace=dd.TraceType.ALL_MESSAGES,
        run_config=dd.RunConfig(
            max_conversation_restarts=int(restart),
            max_conversation_correction_steps=int(not restart),
        ),
    )
    row = run(column, {"writer": writer, "judge": judge})
    assert client.acompletion.call_count == 3
    assert calls == [(provider, "lookup", {})]
    expected_roles = ["user", "assistant", "tool", "assistant"]
    if not restart:
        expected_roles.extend(["user", "assistant"])
    assert [message["role"] for message in row["result__trace"]] == expected_roles
    assert writer.usage_stats.tool_usage.total_tool_calls == 1
    assert writer.usage_stats.tool_usage.total_tool_call_turns == 1
    assert (
        client.acompletion.call_args_list[2].args[0].messages[1]["tool_calls"][0]["id"]
        == "lookup-1"
    )
    assert text(client.acompletion.call_args_list[2].args[0].messages[2]) == (
        "Found the incident."
    )


def test_concurrent_rows_share_resources_without_sharing_history():
    async def exercise():
        writer, client = facade()
        calls = Counter()

        async def respond(request):
            row_id = "row-a" if "row-a" in text(request.messages[0]) else "row-b"
            calls[row_id] += 1
            await asyncio.sleep(0)
            content = "{}" if calls[row_id] == 1 else json.dumps({"value": row_id})
            return ChatCompletionResponse(message=AssistantMessage(content=content))

        client.acompletion.side_effect = respond
        column = LLMStructuredColumnWithFeedback(
            name="result",
            generation_schema=State,
            model_alias="writer",
            prompt="Generate {{ row_id }}.",
            with_trace=dd.TraceType.ALL_MESSAGES,
            run_config=dd.RunConfig(
                max_conversation_restarts=0, max_conversation_correction_steps=1
            ),
        )
        rows = await asyncio.gather(
            *[
                column.generator_function(
                    {"row_id": row_id}, column.generator_params, {"writer": writer}
                )
                for row_id in ("row-a", "row-b")
            ]
        )
        for row, other in zip(rows, ("row-b", "row-a"), strict=True):
            assert row["result"] == {"value": row["row_id"]}
            assert other not in json.dumps(row["result__trace"])
            assert len(row["result__trace"]) == 4 and row["result__attempts"] == 2
        assert calls == {"row-a": 2, "row-b": 2}

    asyncio.run(exercise())


def test_field_validation_feedback_reports_location_and_message():
    feedbacks = []

    async def generate(row, models, feedback):
        feedbacks.append(feedback)
        return State(value=17 if len(feedbacks) == 1 else "ready"), []

    column = CustomColumnWithFeedback(
        name="result",
        generation_function=generate,
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=1
        ),
    )
    assert run(column)["result"] == {"value": "ready"}
    _, report = feedbacks[1].split("Validation feedback:\n", 1)
    assert json.loads(report) == [
        {"loc": ["value"], "msg": "Input should be a valid string"}
    ]


@pytest.mark.parametrize(
    "histories", [None, (), {"wrong": []}, {"state": ()}, {"state": ["bad message"]}]
)
def test_invalid_trace_results_fail_before_judging(histories):
    judge, client = facade([])

    async def generate(row, models, feedback):
        return State(value="ready"), histories

    column = CustomColumnWithFeedback(
        name="result",
        generation_function=generate,
        judges=[judge_feedback()],
        with_trace=dd.TraceType.ALL_MESSAGES,
        trace_names=["state"],
        run_config=dd.RunConfig(
            max_conversation_correction_steps=2, max_conversation_restarts=2
        ),
    )
    with pytest.raises(TypeError, match="histories"):
        run(column, {"judge": judge})
    assert client.acompletion.call_count == 0


def test_explicit_conversation_retains_failed_parses_and_independent_trace_snapshots():
    async def check():
        writer, _ = facade(["{}", '{"value":"first"}', '{"value":"second"}'])
        conversation = Conversation()
        options = dict(
            row={"step": 1},
            models={writer.model_alias: writer},
            model_alias=writer.model_alias,
            prompt="Generate step {{ step }}.",
            system_prompt="Initial instructions.",
            generation_schema=State,
            conversation=conversation,
        )
        with pytest.raises(ModelGenerationValidationFailureError):
            await generate_structured(**options)
        assert conversation.messages[-1].content == "{}"
        _, first_trace = await generate_structured(
            **options, feedback="Correct the schema."
        )
        snapshot = [message.to_dict() for message in first_trace]
        changed = {
            **options,
            "row": {"step": 2},
            "system_prompt": "Updated instructions.",
        }
        _, second_trace = await generate_structured(**changed)
        assert [message.to_dict() for message in first_trace] == snapshot
        assert len(first_trace) == 5 and len(second_trace) == 7
        assert second_trace[0].content == "Updated instructions."
        assert second_trace[-2].content.startswith("Generate step 2.")
        assert (
            sum(
                (message.content or "").count("<response_schema>\n")
                for message in second_trace
            )
            == 1
        )

    asyncio.run(check())


@pytest.mark.parametrize(
    "reason, hint",
    [
        ("length", "Increase inference_parameters.max_tokens"),
        (
            "model_context_window_exceeded",
            "increasing inference_parameters.max_tokens will not help",
        ),
    ],
)
def test_truncated_child_ends_the_custom_attempt_without_judging_or_restarting(
    reason, hint
):
    message = AssistantMessage(content='{"value":')
    writer, client = facade(
        [
            ChatCompletionResponse(
                message=message,
                choices=[ChatCompletionChoice(message=message, finish_reason=reason)],
            )
        ]
    )
    judge, judge_client = facade([])

    async def generate(row, models, feedback, *, conversations):
        return await generate_structured(
            row=row,
            models=models,
            model_alias="writer",
            prompt="Generate state.",
            generation_schema=State,
            conversation=conversations["state"],
            feedback=feedback,
        )

    column = CustomColumnWithFeedback(
        name="result",
        generation_function=generate,
        model_aliases=["writer"],
        judges=[judge_feedback()],
        with_conversations=True,
        run_config=dd.RunConfig(
            max_conversation_correction_steps=2, max_conversation_restarts=3
        ),
    )
    with pytest.raises(TruncatedGenerationError, match=hint):
        run(column, {"writer": writer, "judge": judge})
    assert (
        client.acompletion.call_count == 1 and judge_client.acompletion.call_count == 0
    )


@pytest.mark.parametrize(
    "history, error",
    [
        ("seeded", "empty message history"),
        ("answered", "already contains a response"),
    ],
)
def test_ambiguous_conversation_calls_preserve_history_without_calling_the_model(
    history, error
):
    async def check():
        writer, client = facade(['{"value":"ready"}', '{"value":"updated"}'])
        conversation = Conversation()
        if history == "seeded":
            conversation = Conversation.model_validate(
                {"messages": [{"role": "user", "content": "Existing context."}]}
            )
        options = dict(
            row={},
            models={writer.model_alias: writer},
            model_alias=writer.model_alias,
            prompt="Generate state.",
            generation_schema=State,
            conversation=conversation,
            run_config=dd.RunConfig(
                max_conversation_correction_steps=2, max_conversation_restarts=1
            ),
        )
        if history == "answered":
            await generate_structured(**options)
        before = [message.to_dict() for message in conversation.messages]
        calls = client.acompletion.call_count
        with pytest.raises(InvalidConfigError, match=error):
            await generate_structured(**options)
        assert client.acompletion.call_count == calls
        assert [message.to_dict() for message in conversation.messages] == before
        if history == "answered":
            value, trace = await generate_structured(
                **options, feedback="Revise state."
            )
            assert value == State(value="updated")
            assert trace[-2].content == "Revise state."

    asyncio.run(check())


@pytest.mark.parametrize(
    "awaitable, result, message",
    [
        (False, (State(value="ready"), []), "awaitable"),
        (True, {"value": "ready"}, "Pydantic model, trace"),
        (True, ({"value": "ready"}, []), "Pydantic model, trace"),
    ],
)
def test_invalid_callback_results_fail_without_retry(awaitable, result, message):
    calls = []

    def callback(row, models, feedback):
        calls.append(feedback)
        return result

    async def async_callback(row, models, feedback):
        return callback(row, models, feedback)

    column = CustomColumnWithFeedback(
        name="result",
        generation_function=async_callback if awaitable else callback,
        run_config=dd.RunConfig(
            max_conversation_restarts=1, max_conversation_correction_steps=2
        ),
    )
    with pytest.raises(TypeError, match=message):
        run(column)
    assert calls == [""]
