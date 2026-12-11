# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise shared feedback across structured and incremental generation."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import create_autospec

import data_designer.config as dd
import pandas as pd
import pytest
from data_designer.config.errors import InvalidConfigError
from data_designer.config.utils.io_helpers import serialize_data
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.base import ModelClient
from data_designer.engine.models.clients.adapters.openai_compatible import (
    OpenAICompatibleClient,
)
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from data_designer.engine.models.errors import ModelGenerationValidationFailureError
from data_designer.engine.models.facade import ModelFacade
from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe
from data_designer.engine.models.utils import ChatMessage
from data_designer.interface import DataDesigner
from pydantic import BaseModel, model_validator

from nemo_memory_datasets.generators import (
    CustomColumnWithFeedback,
    JudgeFeedback,
    LLMStructuredColumnWithFeedback,
    generate_structured,
)


class _State(BaseModel):
    record_id: str
    status: str


class _Environment(BaseModel):
    accounts: _State
    tickets: _State

    @model_validator(mode="after")
    def references_match(self):
        if self.accounts.record_id != self.tickets.record_id:
            raise ValueError("Tickets must reference the generated account ID.")
        return self


async def _incremental(row, models, feedback, *, conversations):
    states = {}
    traces = {}
    for server in ("accounts", "tickets"):
        state, messages = await generate_structured(
            row={
                **row,
                "server": server,
                "states": {
                    key: value.model_dump(mode="json") for key, value in states.items()
                },
            },
            models=models,
            model_alias="writer",
            conversation=conversations[server],
            prompt="Generate {{ server }} for {{ ticket }} using {{ states }}.",
            system_prompt="Preserve {{ ticket }}.",
            generation_schema=_State,
            feedback=feedback,
        )
        states[server] = state
        traces[server] = messages
    return _Environment(**states), traces


def _judge() -> JudgeFeedback:
    return JudgeFeedback(
        column=dd.LLMJudgeColumnConfig(
            name="environment_quality",
            model_alias="judge",
            prompt="Judge {{ environment }} for {{ ticket }} under {{ policy }}.",
            with_trace=dd.TraceType.ALL_MESSAGES,
            scores=[
                dd.Score(
                    name="ready",
                    description="Both server states are ready.",
                    options={0: "Needs repair", 1: "Ready"},
                )
            ],
        ),
        min_scores={"ready": 1},
    )


def _column(retries=3, **kwargs):
    return CustomColumnWithFeedback(
        with_conversations=True,
        name="environment",
        generation_function=_incremental,
        required_columns=["ticket"],
        model_aliases=["writer"],
        judges=[_judge()],
        with_trace=dd.TraceType.ALL_MESSAGES,
        trace_names=["accounts", "tickets"],
        run_config=dd.RunConfig(
            max_conversation_correction_steps=retries, max_conversation_restarts=0
        ),
        **kwargs,
    )


def _state(record_id="account-1", status="ready"):
    return serialize_data(dict(record_id=record_id, status=status))


def _verdict(score):
    return serialize_data(
        {"ready": {"score": score, "reasoning": "Set both statuses to ready."}}
    )


def _facade(alias, responses):
    client = create_autospec(ModelClient, instance=True, spec_set=True)
    client.acompletion.side_effect = [
        response
        if isinstance(response, Exception)
        else ChatCompletionResponse(message=AssistantMessage(content=response))
        for response in responses
    ]
    facade = ModelFacade(
        model_config=dd.ModelConfig(alias=alias, model=alias, provider="test"),
        model_provider_registry=ModelProviderRegistry(
            providers=[
                dd.ModelProvider(
                    name="test", endpoint="http://localhost", provider_type="openai"
                )
            ]
        ),
        client=client,
    )
    return facade, client


def _run(column, models, **extra_inputs):
    row = {"ticket": "INC-42", "policy": "Preserve IDs.", **extra_inputs}
    return asyncio.run(column.generator_function(row, column.generator_params, models))


def _prompts(client):
    return [
        serialize_data(call.args[0].messages)
        for call in client.acompletion.call_args_list
    ]


def test_incremental_validation_and_judging_share_one_budget():
    writer, writer_client = _facade(
        "writer",
        [
            _state(),
            _state("missing"),
            _state(status="draft"),
            _state(status="draft"),
            "{}",
            _state(),
            _state(),
        ],
    )
    judge, judge_client = _facade("judge", [_verdict(0), _verdict(1)])
    row = _run(_column(), {"writer": writer, "judge": judge})
    assert row["environment__attempts"] == 4
    assert row["environment"] == {
        "accounts": {"record_id": "account-1", "status": "ready"},
        "tickets": {"record_id": "account-1", "status": "ready"},
    }
    assert writer_client.acompletion.call_count == 7
    assert judge_client.acompletion.call_count == 2
    assert len(row["environment__accounts__trace"]) == 9
    assert len(row["environment__tickets__trace"]) == 7
    writer_prompts = _prompts(writer_client)
    assert "Tickets must reference the generated account ID." in writer_prompts[2]
    assert "Set both statuses to ready." in writer_prompts[4]
    assert "Set both statuses to ready." in writer_prompts[5]
    assert "response_schema" in writer_prompts[5]
    assert "Validation feedback:" in writer_prompts[6]
    assert "Set both statuses to ready." in writer_prompts[6]
    assert "account-1" in writer_prompts[1]
    assert "missing" not in _prompts(judge_client)[0]
    assert '"status": "ready"' in serialize_data(row["environment"])
    assert row["environment_quality"]["ready"]["score"] == 1


@pytest.mark.parametrize("failure", ["first_call", "second_call", "aggregate"])
def test_incremental_validation_exhaustion_skips_judges(failure):
    responses = {
        "first_call": ["{}"],
        "second_call": [_state(), "{}"],
        "aggregate": [_state(), _state("missing")],
    }[failure]
    writer, writer_client = _facade("writer", responses * 2)
    judge, judge_client = _facade("judge", [])
    with pytest.raises(ModelGenerationValidationFailureError):
        _run(_column(retries=1), {"writer": writer, "judge": judge})
    assert writer_client.acompletion.call_count == len(responses) * 2
    assert judge_client.acompletion.call_count == 0


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_custom_generator_implementation_errors_propagate(error_type):
    calls = 0

    async def generate(row, models, feedback):
        nonlocal calls
        calls += 1
        raise error_type("implementation failed")

    column = CustomColumnWithFeedback(
        name="value",
        generation_function=generate,
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=3
        ),
    )
    with pytest.raises(error_type, match="implementation failed"):
        _run(column, {})
    assert calls == 1


@pytest.mark.parametrize("fail_after_rejection", [False, True])
def test_column_outputs_are_committed_after_the_feedback_loop(fail_after_rejection):
    source = {"ticket": '{"id":"INC-42"}', "policy": "Preserve IDs."}
    row = dict(source)
    calls = 0

    async def generate(record, models, feedback):
        nonlocal calls
        calls += 1
        assert row == source
        if fail_after_rejection and calls == 2:
            raise RuntimeError("Generation failed.")
        return _State(
            record_id="account-1", status="draft" if calls == 1 else "ready"
        ), []

    judge, client = _facade("judge", [_verdict(0), _verdict(1)])
    responses = client.acompletion.side_effect

    async def evaluate(*args, **kwargs):
        assert row == source
        return next(responses)

    client.acompletion.side_effect = evaluate
    column = CustomColumnWithFeedback(
        name="environment",
        generation_function=generate,
        judges=[_judge()],
        run_config=dd.RunConfig(
            max_conversation_correction_steps=1, max_conversation_restarts=0
        ),
    )
    operation = column.generator_function(
        row, column.generator_params, {"judge": judge}
    )
    if fail_after_rejection:
        with pytest.raises(RuntimeError, match="Generation failed"):
            asyncio.run(operation)
        assert row == source
    else:
        result = asyncio.run(operation)
        assert result is row
        assert row["environment"] == {"record_id": "account-1", "status": "ready"}
        assert row["environment_quality"]["ready"]["score"] == 1
        assert row["environment__attempts"] == 2


def test_native_pipeline_exposes_custom_feedback_outputs(tmp_path: Path, monkeypatch):
    responses = iter([_state(), _state("missing"), _state(), _state()])

    async def completion(self, request):
        prompt = serialize_data(request.messages)
        if "INC-42" not in prompt:
            content = "OK"
        else:
            content = next(responses) if request.model == "writer" else _verdict(1)
        return ChatCompletionResponse(message=AssistantMessage(content=content))

    # DataDesigner constructs clients internally; replace the provider boundary.
    # Offline model boundary: fixed responses exercise real generation, repair, filtering, and serialization without inference requests. Replace with an explicit client seam if this boundary is refactored.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(OpenAICompatibleClient, "acompletion", completion)
    seed = tmp_path / "seed.parquet"
    pd.DataFrame({"ticket": ["INC-42"], "policy": ["Preserve IDs."]}).to_parquet(seed)
    builder = dd.DataDesignerConfigBuilder(
        model_configs=[
            dd.ModelConfig(alias=alias, model=alias, provider="test")
            for alias in ("writer", "judge")
        ]
    ).with_seed_dataset(
        dd.LocalFileSeedSource(path=str(seed)),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )
    column = _column(retries=1)
    builder.add_column(column)
    builder.add_column(
        dd.ExpressionColumnConfig(
            name="trace_length",
            expr="{{ environment__tickets__trace | length }}",
            dtype="int",
        )
    )
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[
            dd.ModelProvider(
                name="test",
                endpoint="http://localhost",
                provider_type="openai",
                api_key="unused",
            )
        ],
    )
    designer.set_run_config(column.generator_params.run_config)
    result = designer.create(builder, num_records=1, dataset_name="custom-feedback")
    row = result.load_dataset().iloc[0]
    assert row["environment__attempts"] == 2
    assert row["environment_quality"]["ready"]["score"] == 1
    assert row["environment"]["tickets"]["record_id"] == "account-1"
    assert row["trace_length"] == 5


@pytest.mark.parametrize("custom", [False, True])
def test_feedback_copies_decoded_inputs_without_reinterpreting_nested_strings(custom):
    payload = {
        "literal": '{"ready": true}',
        "number": "123",
        "arguments_json": '{"query": "hello"}',
    }
    contexts = []
    validations = []

    class Candidate(_State):
        @model_validator(mode="after")
        def count_validations(self):
            validations.append(self.record_id)
            return self

    def finalize(candidate, context):
        assert context == {"ticket": payload}
        contexts.append(deepcopy(context))
        context["ticket"].clear()
        return candidate

    prompt = (
        "literal_is_string={{ ticket.literal is string }}; "
        "number_is_string={{ ticket.number is string }}; "
        "arguments_are_string={{ ticket.arguments_json is string }}"
    )

    async def generate(row, models, feedback):
        assert row == {"ticket": payload}
        result = await generate_structured(
            row=row,
            models=models,
            model_alias="writer",
            prompt=prompt,
            system_prompt=prompt,
            generation_schema=Candidate,
            finalizer=finalize,
            finalizer_required_columns=["ticket"],
            feedback=feedback,
        )
        assert row == {"ticket": payload}
        row["ticket"].clear()
        assert models.pop("writer") is writer
        return result

    judge = _judge()
    judge.column.prompt = (
        "number_is_string={{ ticket.number is string }}; "
        "policy_is_string={{ policy.rule is string }}; "
        "id_is_string={{ environment.record_id is string }}; "
        "status_is_string={{ environment.status is string }}"
    )
    mode = (
        dict(
            generation_function=generate,
            required_columns=["ticket"],
            model_aliases=["writer"],
        )
        if custom
        else dict(
            model_alias="writer",
            prompt=prompt,
            system_prompt=prompt,
            generation_schema=Candidate,
            finalizer=finalize,
            finalizer_required_columns=["ticket"],
        )
    )
    factory = CustomColumnWithFeedback if custom else LLMStructuredColumnWithFeedback
    column = factory(
        name="environment",
        judges=[judge],
        run_config=dd.RunConfig(max_conversation_correction_steps=1),
        **mode,
    )
    expected = {"record_id": "123", "status": '{"ready": true}'}
    writer, writer_client = _facade("writer", [serialize_data(expected)] * 2)
    judge_model, judge_client = _facade("judge", [_verdict(0), _verdict(1)])
    source = {"ticket": deepcopy(payload), "policy": {"rule": "123"}}
    models = {"writer": writer, "judge": judge_model}
    row = _run(column, models, **source, hidden="private")
    assert row["environment__attempts"] == 2
    assert contexts == [{"ticket": payload}, {"ticket": payload}]
    assert validations == ["123", "123"]
    assert row["ticket"] == source["ticket"]
    assert row["policy"] == source["policy"]
    assert row["hidden"] == "private" and row["environment"] == expected
    assert models == {"writer": writer, "judge": judge_model}
    for client in (writer_client, judge_client):
        for call in client.acompletion.call_args_list:
            # Every type check in user and system prompts must remain true.
            messages = serialize_data(call.args[0].messages)
            assert "is_string=True" in messages
            assert "string=False" not in messages


def test_standalone_structured_helper_uses_configured_judges_and_logical_inputs():
    source = {"ticket": {"id": "123"}, "policy": {"rule": '{"ready": true}'}}
    row = deepcopy(source)
    first = _judge()
    first.column.prompt = (
        "status_is_string={{ candidate.status is string }}; "
        "id_is_string={{ ticket.id is string }}; "
        "rule_is_string={{ policy.rule is string }}"
    )
    second = first.model_copy(deep=True)
    second.column.name = "policy_quality"
    writer, writer_client = _facade(
        "writer", [_state(status="123"), _state(status="true")]
    )
    judge, judge_client = _facade(
        "judge", [_verdict(0), _verdict(1), _verdict(1), _verdict(1)]
    )

    def finalize(candidate, context):
        assert context == source
        context["ticket"].clear()
        return candidate

    candidate, trace = asyncio.run(
        generate_structured(
            row=row,
            models={"writer": writer, "judge": judge},
            model_alias="writer",
            prompt="Generate state.",
            generation_schema=_State,
            finalizer=finalize,
            finalizer_required_columns=list(source),
            judges=[first, second],
            run_config=dd.RunConfig(
                max_conversation_correction_steps=1, max_conversation_restarts=0
            ),
        )
    )
    assert candidate.status == "true" and row == source
    assert writer_client.acompletion.call_count == 2
    assert judge_client.acompletion.call_count == 4
    assert all("string=False" not in prompt for prompt in _prompts(judge_client))
    assert all("status_is_string=True" in prompt for prompt in _prompts(judge_client))
    assert first.column.name in trace[-2].content
    assert second.column.name not in trace[-2].content
    assert len(trace) == 4


@pytest.mark.parametrize(
    "options, message",
    [
        ({"models": {}}, "Missing generation models"),
        ({"name": "environment_quality"}, "names must differ"),
        ({"generation_schema": {}}, "subclass of BaseModel"),
        ({"prompt": None}, "Invalid generation configuration"),
        ({"drop": True}, "do not support"),
        (
            {"multi_modal_context": [dd.ImageContext(column_name="image")]},
            "multi_modal_context",
        ),
    ],
)
def test_standalone_configuration_fails_before_model_calls(options, message):
    writer, writer_client = _facade("writer", [])
    judge, judge_client = _facade("judge", [])
    arguments = dict(
        row={},
        models={"writer": writer, "judge": judge},
        model_alias="writer",
        prompt="Generate state.",
        generation_schema=_State,
        judges=[_judge()],
    )
    arguments.update(options)
    with pytest.raises(InvalidConfigError, match=message):
        asyncio.run(generate_structured(**arguments))
    assert (
        writer_client.acompletion.call_count == judge_client.acompletion.call_count == 0
    )


@pytest.mark.parametrize("image_judge", [0, 1])
def test_standalone_rejects_judge_image_context_before_model_calls(image_judge):
    writer, writer_client = _facade("writer", [_state()])
    judge, judge_client = _facade("judge", [_verdict(1), _verdict(1)])
    judges = [_judge(), _judge()]
    judges[1].column.name = "second_quality"
    judges[image_judge].column.multi_modal_context = [
        dd.ImageContext(column_name="screenshot")
    ]

    with pytest.raises(InvalidConfigError, match="multi_modal_context"):
        asyncio.run(
            generate_structured(
                name="environment",
                row={"ticket": "INC-42", "policy": "Preserve IDs."},
                models={"writer": writer, "judge": judge},
                model_alias="writer",
                prompt="Generate state.",
                generation_schema=_State,
                judges=judges,
            )
        )
    assert writer_client.acompletion.call_count == 0
    assert judge_client.acompletion.call_count == 0


@pytest.mark.parametrize("mode", ["async", "sync", "structured"])
def test_custom_callbacks_own_recovery_for_native_and_structured_calls(mode):
    recipe = PydanticResponseRecipe(_State)

    async def generate(row, models, feedback):
        assert models["writer"] is writer
        if mode == "structured":
            return await generate_structured(
                row=row,
                models=models,
                model_alias="writer",
                prompt="Generate state.",
                generation_schema=_State,
                feedback=feedback,
            )
        call = writer.generate if mode == "sync" else writer.agenerate
        result = call(
            prompt=recipe.apply_recipe_to_user_prompt("Generate state.") + feedback,
            parser=recipe.parse,
            max_correction_steps=0,
            max_conversation_restarts=0,
        )
        return result if mode == "sync" else await result

    writer, client = _facade("writer", ["{}", _state()])
    if mode == "sync":
        client.completion.side_effect = client.acompletion.side_effect
    completion = client.completion if mode == "sync" else client.acompletion
    column = CustomColumnWithFeedback(
        name="state",
        generation_function=generate,
        model_aliases=["writer"],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=1
        ),
    )
    row = _run(column, {"writer": writer})
    assert row["state__attempts"] == completion.call_count == 2
    assert row["state"] == {"record_id": "account-1", "status": "ready"}
    messages = completion.call_args.args[0].messages
    assert len(messages) == 1
    assert "Validation feedback:" in serialize_data(messages)
    assert [len(call.args[0].messages) for call in completion.call_args_list] == [1, 1]


@pytest.mark.parametrize(
    "trace_type, named, reasoning",
    [
        (dd.TraceType.ALL_MESSAGES, False, False),
        (dd.TraceType.ALL_MESSAGES, True, True),
        (dd.TraceType.LAST_MESSAGE, True, True),
        (dd.TraceType.NONE, True, True),
    ],
)
def test_trace_storage_preserves_shapes_and_column_policy(
    tmp_path, trace_type, named, reasoning
):
    histories = {
        server: [
            ChatMessage.as_user(f"Generate {server}."),
            ChatMessage.as_assistant(
                '{"literal": "{{ untouched }}"}',
                reasoning_content=f"  {server} reasoning  ",
            ),
            ChatMessage(role="tool", content="tool result"),
        ]
        for server in ("accounts", "tickets")
    }
    histories["empty"] = []

    async def generate(row, models, feedback):
        return _State(
            record_id="account-1", status="ready"
        ), histories if named else histories["accounts"]

    column = CustomColumnWithFeedback(
        name="environment",
        generation_function=generate,
        run_config=dd.RunConfig(max_conversation_restarts=0),
        with_trace=trace_type,
        extract_reasoning_content=reasoning,
        trace_names=list(histories) if named else None,
    )
    row = _run(column, {})
    for server in histories if named else ["accounts"]:
        prefix = f"environment__{server}" if named else "environment"
        history = histories[server]
        if reasoning:
            assert row[f"{prefix}__reasoning_content"] == (
                f"{server} reasoning" if history else None
            )
        if trace_type != dd.TraceType.NONE:
            expected = (
                history if trace_type == dd.TraceType.ALL_MESSAGES else history[1:2]
            )
            assert row[f"{prefix}__trace"] == [
                message.to_dict() for message in expected
            ]
    assert set(column.side_effect_columns) <= row.keys()
    if trace_type != dd.TraceType.NONE:
        path = tmp_path / "traces.parquet"
        pd.DataFrame([row]).to_parquet(path)
        restored = json.loads(pd.read_parquet(path).to_json(orient="records"))[0]
        # Parquet fills absent optional message fields with nulls.
        for name in restored:
            if name.endswith("__trace"):
                restored[name] = [
                    ChatMessage(**message).to_dict() for message in restored[name]
                ]
        assert restored == row


@pytest.mark.parametrize(
    "options, error",
    [
        ({"trace_names": [""]}, r"trace_names\.0"),
        ({"with_trace": "invalid"}, "Input should be"),
        (
            {
                "with_trace": dd.TraceType.ALL_MESSAGES,
                "trace_names": ["accounts"],
                "required_columns": ["environment__accounts__trace"],
            },
            "must not depend",
        ),
    ],
)
def test_invalid_named_history_configuration(options, error):
    with pytest.raises(ValueError, match=error):
        CustomColumnWithFeedback(
            with_conversations=True,
            name="environment",
            generation_function=_incremental,
            run_config=dd.RunConfig(
                max_conversation_restarts=0,
            ),
            **options,
        )


def test_named_history_outputs_cannot_collide_with_judges():
    judge = _judge()
    judge.column.name = "environment__accounts__trace"
    with pytest.raises(ValueError, match="names must differ"):
        CustomColumnWithFeedback(
            with_conversations=True,
            name="environment",
            generation_function=_incremental,
            judges=[judge],
            run_config=dd.RunConfig(
                max_conversation_restarts=0,
            ),
            with_trace=dd.TraceType.ALL_MESSAGES,
            trace_names=["accounts"],
        )
