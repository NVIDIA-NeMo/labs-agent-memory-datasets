# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise judge-guided revision through Data Designer's native model facade."""

import asyncio
import json
from collections import Counter
from functools import partial
from pathlib import Path
from threading import Event, get_ident
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import data_designer.config as dd
import pandas as pd
import pytest
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.base import ModelClient
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from data_designer.engine.models.errors import (
    ModelGenerationValidationFailureError,
    ModelTimeoutError,
)
from data_designer.engine.models.facade import ModelFacade
from data_designer.interface import DataDesigner
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    field_validator,
    model_validator,
)

from nemo_memory_datasets.generators.filtering import apply_stage_filter
from nemo_memory_datasets.generators import (
    JudgeFeedback,
    LLMStructuredColumnWithFeedback,
)
from nemo_memory_datasets.generators.stages.base import StageFilterCriterion
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.generators.stages.task import (
    DatasetTask,
    GeneratedTask,
    GeneratedTaskStep,
)


class _Request(BaseModel):
    text: str


def _generation(**kwargs) -> dict:
    return dict(
        name="request",
        model_alias="writer",
        prompt="Write a request for {{ ticket }}.",
        generation_schema=_Request,
        **kwargs,
    )


def _judge(**kwargs) -> dd.LLMJudgeColumnConfig:
    return dd.LLMJudgeColumnConfig(
        name="quality",
        model_alias="judge",
        prompt="Check {{ request.text }} against ticket {{ ticket }} and {{ policy }}.",
        scores=[
            dd.Score(
                name="actionable",
                description="Clear action and ticket ID.",
                options={0: "Fail", 1: "Pass"},
            )
        ],
        **kwargs,
    )


def _decision_judge(options=None) -> dd.LLMJudgeColumnConfig:
    column = _judge()
    column.scores = [
        dd.Score(
            name="decision",
            description="Whether the request is acceptable.",
            options=options
            if options is not None
            else {
                "reject": "Needs revision.",
                "pass": "Passes.",
                "acceptable": "Acceptable.",
            },
        )
    ]
    return column


def _verdict(score: int, reasoning: str = "Include the ticket ID.") -> str:
    return json.dumps({"actionable": {"score": score, "reasoning": reasoning}})


def _candidate(text: str) -> str:
    return json.dumps({"text": text})


def _facade(
    alias: str, responses: list[str | Exception]
) -> tuple[ModelFacade, MagicMock]:
    client = MagicMock(spec=ModelClient)
    client.acompletion = AsyncMock(
        side_effect=[
            value
            if isinstance(value, Exception)
            else ChatCompletionResponse(message=AssistantMessage(content=value))
            for value in responses
        ]
    )
    return ModelFacade(
        model_config=dd.ModelConfig(alias=alias, model=alias, provider="test"),
        model_provider_registry=ModelProviderRegistry(
            providers=[
                dd.ModelProvider(
                    name="test", endpoint="http://localhost", provider_type="openai"
                )
            ]
        ),
        client=client,
    ), client


def _run(column, models):
    return asyncio.run(
        column.generator_function(
            {"ticket": "INC-42", "policy": "Preserve the ID."},
            column.generator_params,
            models,
        )
    )


def _user_prompts(client: MagicMock) -> list[str]:
    prompts = []
    for call in client.acompletion.call_args_list:
        content = call.args[0].messages[-1]["content"]
        prompts.append(
            content
            if isinstance(content, str)
            else "".join(block["text"] for block in content)
        )
    return prompts


@pytest.mark.parametrize("scores", [[1], [0, 1], [0, 0, 1], [0, 0, 0]])
def test_stop_recover_and_exhaust(scores: list[int]) -> None:
    writer, writer_client = _facade(
        "writer", [_candidate(f"candidate-{i}") for i in range(len(scores))]
    )
    judge, judge_client = _facade("judge", [_verdict(score) for score in scores])
    column = LLMStructuredColumnWithFeedback(
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
    )

    row = _run(column, {"writer": writer, "judge": judge})

    assert row["request"] == {"text": f"candidate-{len(scores) - 1}"}
    assert row["request__attempts"] == len(scores)
    assert row["quality"]["actionable"]["score"] == scores[-1]
    assert (
        writer_client.acompletion.call_count
        == judge_client.acompletion.call_count
        == len(scores)
    )
    assert row["ticket"] == "INC-42"
    if len(scores) > 1:
        revision = json.dumps(
            writer_client.acompletion.call_args_list[1].args[0].messages[-1]["content"]
        )
        assert "candidate-0" in revision
        assert "Include the ticket ID." in revision
        assert "Clear action and ticket ID." in revision
        assert "min_score" in revision
        assert "INC-42" in json.dumps(
            writer_client.acompletion.call_args_list[1].args[0].messages
        )


def test_zero_retry_budget_retains_a_failed_verdict() -> None:
    writer, _ = _facade("writer", [_candidate("candidate")])
    judge, _ = _facade("judge", [_verdict(0)])
    column = LLMStructuredColumnWithFeedback(
        run_config=dd.RunConfig(
            max_conversation_restarts=0,
        ),
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
    )
    row = _run(column, {"writer": writer, "judge": judge})
    assert row["request__attempts"] == 1
    assert row["quality"]["actionable"]["score"] == 0


@pytest.mark.parametrize("retries", [0, 1, 2])
@pytest.mark.parametrize("restarts", [0, 5])
def test_shared_budget_repairs_generator_parsing(retries: int, restarts: int) -> None:
    writer, writer_client = _facade(
        "writer", ["{}"] * retries + [_candidate("Check INC-42.")]
    )
    judge, judge_client = _facade("judge", [_verdict(1)])
    column = LLMStructuredColumnWithFeedback(
        **_generation(with_trace=dd.TraceType.ALL_MESSAGES),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_correction_steps=retries,
            max_conversation_restarts=restarts,
        ),
    )
    row = _run(column, {"writer": writer, "judge": judge})
    assert (
        row["request__attempts"] == writer_client.acompletion.call_count == retries + 1
    )
    assert judge_client.acompletion.call_count == 1
    assert len(row["request__trace"]) == 2 * (retries + 1)
    if retries:
        assert row["request__trace"][1]["role"] == "assistant"
        assert "response_schema" in json.dumps(row["request__trace"][2]["content"])


@pytest.mark.parametrize("response", ["not JSON", _verdict(7)])
def test_judge_format_errors_follow_the_DD_error_path(response: str) -> None:
    writer, writer_client = _facade("writer", [_candidate("candidate")])
    judge, judge_client = _facade("judge", [response])
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
    )
    with pytest.raises(ModelGenerationValidationFailureError):
        _run(column, {"writer": writer, "judge": judge})
    assert (
        writer_client.acompletion.call_count == judge_client.acompletion.call_count == 1
    )


@pytest.mark.parametrize("failed_alias", ["writer", "judge"])
def test_provider_errors_escape_the_quality_loop(failed_alias: str) -> None:
    writer, writer_client = _facade(
        "writer",
        [ModelTimeoutError("offline")]
        if failed_alias == "writer"
        else [_candidate("candidate")],
    )
    judge, judge_client = _facade("judge", [ModelTimeoutError("offline")])
    column = LLMStructuredColumnWithFeedback(
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
    )

    with pytest.raises(ModelTimeoutError):
        _run(column, {"writer": writer, "judge": judge})
    assert writer_client.acompletion.call_count == 1
    assert judge_client.acompletion.call_count == (failed_alias == "judge")


def test_feedback_is_data_and_trace_outputs_are_declared() -> None:
    writer, writer_client = _facade(
        "writer", [_candidate("{{ missing }}"), _candidate("fixed")]
    )
    judge, _ = _facade(
        "judge", [_verdict(0, "Keep {{ missing }} literal."), _verdict(1)]
    )
    column = LLMStructuredColumnWithFeedback(
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
        **_generation(
            with_trace=dd.TraceType.ALL_MESSAGES, extract_reasoning_content=True
        ),
        judges=[
            JudgeFeedback(
                column=_judge(with_trace=dd.TraceType.LAST_MESSAGE),
                min_scores={"actionable": 1},
            )
        ],
    )
    row = _run(column, {"writer": writer, "judge": judge})

    assert "{{ missing }}" in json.dumps(
        writer_client.acompletion.call_args.args[0].messages[-1]["content"]
    )
    assert row["request__trace"][-1]["content"] == [
        {"type": "text", "text": _candidate("fixed")}
    ]
    assert row["request__reasoning_content"] is None
    assert len(row["quality__trace"]) == 1
    assert set(column.side_effect_columns) <= row.keys()
    assert column.required_columns == ["policy", "ticket"]
    assert column.get_model_aliases() == ["judge", "writer"]


@pytest.mark.parametrize("generation_trace", list(dd.TraceType))
@pytest.mark.parametrize("judge_trace", list(dd.TraceType))
def test_native_trace_modes_are_independent(
    generation_trace: dd.TraceType, judge_trace: dd.TraceType
) -> None:
    writer, _ = _facade("writer", [_candidate("first"), "{}", _candidate("fixed")])
    judge, _ = _facade("judge", [_verdict(0), _verdict(1)])
    column = LLMStructuredColumnWithFeedback(
        run_config=dd.RunConfig(
            max_conversation_correction_steps=2, max_conversation_restarts=0
        ),
        **_generation(with_trace=generation_trace),
        judges=[
            JudgeFeedback(
                column=_judge(with_trace=judge_trace), min_scores={"actionable": 1}
            )
        ],
    )
    row = _run(column, {"writer": writer, "judge": judge})

    assert row["request__attempts"] == 3
    for name, mode, content, full_length in (
        ("request", generation_trace, _candidate("fixed"), 6),
        ("quality", judge_trace, _verdict(1), 2),
    ):
        key = f"{name}__trace"
        if mode == dd.TraceType.NONE:
            assert key not in column.side_effect_columns
            assert key not in row
        else:
            assert key in column.side_effect_columns
            assert len(row[key]) == (
                full_length if mode == dd.TraceType.ALL_MESSAGES else 1
            )
            assert row[key][-1]["role"] == "assistant"
            assert row[key][-1]["content"] == [{"type": "text", "text": content}]


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"generation_schema": {}}, "subclass of BaseModel"),
        ({"generation_schema": int}, "subclass of BaseModel"),
        ({"generation_schema": _Request(text="request")}, "subclass of BaseModel"),
        (
            {"prompt": "{{ quality }}"},
            "must not depend",
        ),
    ],
)
def test_invalid_configuration_fails_before_generation(overrides, error) -> None:
    kwargs: dict[str, Any] = dict(
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=error):
        LLMStructuredColumnWithFeedback(**kwargs)


def test_generation_model_identity_and_schema_are_serialized() -> None:
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_restarts=0,
        ),
    )
    assert column.generator_params.generation_model is _Request
    metadata = column.model_dump(mode="json")["generator_params"]["generation_model"]
    assert metadata == {
        "class": f"{_Request.__module__}:{_Request.__qualname__}",
        "schema": _Request.model_json_schema(),
    }


@pytest.mark.parametrize(
    "overrides, error, location",
    [
        ({"min_scores": {}}, "acceptance rule", ()),
        ({"min_scores": {"missing": 1}}, "Unknown judge score", ("min_scores",)),
        (
            {"min_scores": {"actionable": float("nan")}},
            "finite",
            ("min_scores", "actionable"),
        ),
        (
            {"min_scores": {"actionable": 2}},
            "exceeds its maximum available score",
            ("min_scores",),
        ),
        ({"allowed_values": {"actionable": [1]}}, "never both", ()),
        (
            {"allowed_values": {"missing": [1]}},
            "Unknown judge score",
            ("allowed_values",),
        ),
        (
            {"column": _judge().model_copy(update={"drop": True})},
            "must not set skip or drop",
            ("column",),
        ),
        (
            {"column": _judge(skip=dd.SkipConfig(when="{{ ticket is none }}"))},
            "must not set skip or drop",
            ("column",),
        ),
        (
            {
                "column": _judge().model_copy(update={"scores": _judge().scores * 2}),
                "min_scores": {"missing": 1},
                "allowed_values": {"missing": [1]},
            },
            "score names must be unique",
            ("column",),
        ),
    ],
)
def test_invalid_judge_feedback_fails_before_generation(
    overrides, error, location
) -> None:
    kwargs: dict[str, Any] = dict(column=_judge(), min_scores={"actionable": 1})
    kwargs.update(overrides)
    with pytest.raises(ValidationError, match=error) as exc:
        JudgeFeedback(**kwargs)
    assert [item["loc"] for item in exc.value.errors()] == [location]


def test_judge_feedback_reports_independent_rule_errors() -> None:
    with pytest.raises(ValidationError) as exc:
        JudgeFeedback(
            column=_judge(),
            min_scores={"actionable": 2},
            allowed_values={"missing": [1]},
        )
    assert [item["loc"] for item in exc.value.errors()] == [
        ("min_scores",),
        ("allowed_values",),
    ]


@pytest.mark.parametrize(
    "values,error",
    [
        ([], "must not be empty"),
        (["unknown"], "must match its native DD option keys"),
        ([1], "must match its native DD option keys"),
        ([True], "valid integer"),
        ([1.0], "valid integer"),
    ],
)
def test_invalid_allowed_values_fail_before_generation(values, error) -> None:
    with pytest.raises(ValueError, match=error):
        JudgeFeedback(column=_decision_judge(), allowed_values={"decision": values})


def test_acceptance_rules_must_be_supported_by_native_options() -> None:
    with pytest.raises(ValueError, match="must use integer options"):
        JudgeFeedback(column=_decision_judge(), min_scores={"decision": 1})
    with pytest.raises(ValueError, match="must match its native DD option keys"):
        JudgeFeedback(
            column=_decision_judge({1: "Pass"}), allowed_values={"decision": ["1"]}
        )
    with pytest.raises(ValueError, match="at least one option"):
        JudgeFeedback(column=_decision_judge({}), min_scores={"decision": 0})
    assert JudgeFeedback(column=_judge(), min_scores={"actionable": 1}).min_scores == {
        "actionable": 1
    }


@pytest.mark.parametrize(
    "options,allowed,scores",
    [
        (
            {"reject": "Fail", "pass": "Pass", "acceptable": "OK"},
            ["pass", "acceptable"],
            ["reject", "acceptable"],
        ),
        ({0: "Fail", 1: "Pass", 2: "Excellent"}, [1, 2], [0, 2]),
        ({"reject": "Fail", "pass": "Pass"}, ["pass"], ["reject", "reject", "reject"]),
    ],
)
def test_allowed_values_recover_or_exhaust_with_native_judge_outputs(
    options, allowed, scores
) -> None:
    writer, writer_client = _facade(
        "writer", [_candidate(f"candidate-{i}") for i in range(len(scores))]
    )
    judge, judge_client = _facade(
        "judge",
        [
            json.dumps(
                {
                    "decision": {
                        "score": score,
                        "reasoning": "Choose an acceptable decision.",
                    }
                }
            )
            for score in scores
        ],
    )
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        judges=[
            JudgeFeedback(
                column=_decision_judge(options), allowed_values={"decision": allowed}
            )
        ],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
    )
    row = _run(column, {"writer": writer, "judge": judge})
    assert row["request__attempts"] == len(scores)
    assert row["quality"]["decision"]["score"] == scores[-1]
    assert (
        writer_client.acompletion.call_count
        == judge_client.acompletion.call_count
        == len(scores)
    )
    assert column.model_dump(mode="json")["generator_params"]["judges"][0][
        "allowed_values"
    ] == {"decision": allowed}


def test_mixed_acceptance_rules_require_all_criteria_and_describe_failures() -> None:
    config = _decision_judge()
    config.scores.append(
        dd.Score(
            name="clarity",
            description="A clear request.",
            options={1: "Poor", 3: "Unclear", 4: "Clear", 5: "Very clear"},
        )
    )
    verdicts = [(3, "reject"), (4, "reject"), (5, "acceptable")]
    writer, writer_client = _facade("writer", [_candidate("candidate")] * 3)
    judge, judge_client = _facade(
        "judge",
        [
            json.dumps(
                {
                    "clarity": {"score": clarity, "reasoning": "Clarify the action."},
                    "decision": {
                        "score": decision,
                        "reasoning": "Make the request acceptable.",
                    },
                }
            )
            for clarity, decision in verdicts
        ],
    )
    row = _run(
        LLMStructuredColumnWithFeedback(
            **_generation(),
            judges=[
                JudgeFeedback(
                    column=config,
                    min_scores={"clarity": 4},
                    allowed_values={"decision": ["pass", "acceptable"]},
                )
            ],
            run_config=dd.RunConfig(
                max_conversation_restarts=0, max_conversation_correction_steps=2
            ),
        ),
        {"writer": writer, "judge": judge},
    )

    feedbacks = []
    for call in writer_client.acompletion.call_args_list[1:]:
        content = call.args[0].messages[-1]["content"]
        prompt = (
            content
            if isinstance(content, str)
            else "".join(block["text"] for block in content)
        )
        feedbacks.append(
            json.loads(prompt.split("Failed judge criteria:\n", 1)[1])["quality"]
        )
    assert feedbacks[0]["clarity"] == {
        "score": 3,
        "reasoning": "Clarify the action.",
        "description": "A clear request.",
        "min_score": 4,
    }
    assert feedbacks[0]["decision"] == {
        "score": "reject",
        "reasoning": "Make the request acceptable.",
        "description": "Whether the request is acceptable.",
        "allowed_values": ["pass", "acceptable"],
    }
    assert set(feedbacks[1]) == {"decision"}
    assert row["request__attempts"] == judge_client.acompletion.call_count == 3
    assert row["quality"]["decision"]["score"] == "acceptable"


@pytest.mark.parametrize(
    "dependency", [None, "{{ quality }}", "{{ request__attempts }}"]
)
def test_judges_require_unique_independent_outputs(dependency: str | None) -> None:
    first = _judge()
    second = first.model_copy(
        update={"name": "style", "prompt": dependency or first.prompt}
    )
    if dependency is None:
        second.name = first.name
    with pytest.raises(ValueError, match="names must differ|must not depend"):
        LLMStructuredColumnWithFeedback(
            **_generation(),
            judges=[
                JudgeFeedback(column=column, min_scores={"actionable": 1})
                for column in (first, second)
            ],
            run_config=dd.RunConfig(
                max_conversation_restarts=0, max_conversation_correction_steps=2
            ),
        )


def test_config_serialization_includes_retry_policy_and_nested_prompts() -> None:
    generation = _generation()
    run_config = dd.RunConfig(
        max_conversation_correction_steps=2, max_conversation_restarts=1
    )
    column = LLMStructuredColumnWithFeedback(
        run_config=run_config,
        **generation,
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
    )
    generation["prompt"] = "Changed by the caller."
    run_config.max_conversation_correction_steps = 0
    run_config.max_conversation_restarts = 0
    params = column.model_dump(mode="json")["generator_params"]
    assert params["generation"]["prompt"] == "Write a request for {{ ticket }}."
    assert params["judges"][0]["column"]["scores"][0]["name"] == "actionable"
    assert params["judges"][0]["min_scores"] == {"actionable": 1.0}
    assert params["run_config"]["max_conversation_correction_steps"] == 2
    assert params["run_config"]["max_conversation_restarts"] == 1


def test_all_selected_scores_must_meet_their_inclusive_minimum() -> None:
    judge_config = _judge()
    judge_config.scores.append(
        dd.Score(
            name="clarity",
            description="A clear request.",
            options={1: "Unclear", 2: "Clear", 3: "Very clear"},
        )
    )
    first = json.loads(_verdict(1)) | {
        "clarity": {"score": 1, "reasoning": "Name the action."}
    }
    second = json.loads(_verdict(1)) | {
        "clarity": {"score": 2, "reasoning": "Clear action."}
    }
    writer, writer_client = _facade(
        "writer", [_candidate("first"), _candidate("second")]
    )
    judge, _ = _facade("judge", [json.dumps(first), json.dumps(second)])
    column = LLMStructuredColumnWithFeedback(
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
        **_generation(),
        judges=[
            JudgeFeedback(
                column=judge_config, min_scores={"actionable": 1, "clarity": 2}
            )
        ],
    )

    row = _run(column, {"writer": writer, "judge": judge})

    assert row["request__attempts"] == 2
    revision = json.dumps(
        writer_client.acompletion.call_args.args[0].messages[-1]["content"]
    )
    assert "Name the action." in revision
    assert "Include the ticket ID." not in revision


def test_all_judges_run_again_and_only_current_failures_become_feedback() -> None:
    writer, writer_client = _facade(
        "writer", [_candidate("first"), _candidate("second"), _candidate("fixed")]
    )
    judge, judge_client = _facade(
        "judge", [_verdict(0, "Fix the ID."), _verdict(1), _verdict(1)]
    )
    editor, editor_client = _facade(
        "editor",
        [
            json.dumps({"decision": {"score": score, "reasoning": reasoning}})
            for score, reasoning in [
                ("reject", "Name the action."),
                ("reject", "Use a direct verb."),
                ("pass", "Clear request."),
            ]
        ],
    )
    style = _decision_judge().model_copy(
        update={
            "name": "style",
            "model_alias": "editor",
            "with_trace": dd.TraceType.ALL_MESSAGES,
        }
    )
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        judges=[
            JudgeFeedback(column=_judge(), min_scores={"actionable": 1}),
            JudgeFeedback(
                column=style, allowed_values={"decision": ["pass", "acceptable"]}
            ),
        ],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
    )
    row = _run(column, {"writer": writer, "judge": judge, "editor": editor})

    assert row["request__attempts"] == 3
    assert row["quality"]["actionable"]["score"] == 1
    assert row["style"]["decision"]["score"] == "pass"
    assert (
        judge_client.acompletion.call_count == editor_client.acompletion.call_count == 3
    )
    first_feedback = json.dumps(
        writer_client.acompletion.call_args_list[1].args[0].messages
    )
    assert all(
        value in first_feedback
        for value in ("quality", "style", "Fix the ID.", "Name the action.")
    )
    final_feedback = json.dumps(
        writer_client.acompletion.call_args_list[2].args[0].messages[-1]
    )
    assert "Use a direct verb." in final_feedback
    assert "Fix the ID." not in final_feedback
    assert "style__trace" in column.side_effect_columns
    assert row["style__trace"][-1]["role"] == "assistant"
    assert column.get_model_aliases() == ["editor", "judge", "writer"]


@pytest.mark.parametrize("retries", [0, 1, 2])
@pytest.mark.parametrize("restarts", [0, 5])
def test_shared_budget_bounds_parser_exhaustion(retries: int, restarts: int) -> None:
    attempts = (retries + 1) * (restarts + 1)
    writer, writer_client = _facade("writer", ["{}"] * attempts)
    judge, judge_client = _facade("judge", [])
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_correction_steps=retries,
            max_conversation_restarts=restarts,
        ),
    )
    with pytest.raises(ModelGenerationValidationFailureError):
        _run(column, {"writer": writer, "judge": judge})
    assert writer_client.acompletion.call_count == attempts
    assert judge_client.acompletion.call_count == 0


@pytest.mark.parametrize(
    "responses,final_score,judge_calls",
    [
        (["{}", _candidate("first"), _candidate("last")], 0, 2),
        ([_candidate("first"), "{}", _candidate("last")], 1, 2),
        ([_candidate("first"), "{}", "{}"], None, 1),
        (["not JSON", "{}", _candidate("last")], 0, 1),
    ],
)
def test_parsing_and_judge_feedback_share_one_budget(
    responses, final_score, judge_calls
) -> None:
    writer, writer_client = _facade("writer", responses)
    judge, judge_client = _facade("judge", [_verdict(0), _verdict(final_score or 0)])
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_correction_steps=2, max_conversation_restarts=0
        ),
    )
    if final_score is None:
        with pytest.raises(ModelGenerationValidationFailureError):
            _run(column, {"writer": writer, "judge": judge})
    else:
        row = _run(column, {"writer": writer, "judge": judge})
        assert row["request__attempts"] == 3
        assert row["request"] == {"text": "last"}
        assert row["quality"]["actionable"]["score"] == final_score
    assert writer_client.acompletion.call_count == 3
    assert judge_client.acompletion.call_count == judge_calls
    if responses[1] == "{}":
        prompts = _user_prompts(writer_client)
        feedback = prompts[2].removeprefix(prompts[0])
        judge_feedback, validation_feedback = feedback.split(
            "\n\nRevise the previous candidate to fix these validation errors.\n"
        )
        assert validation_feedback.startswith("Validation feedback:\n")
        assert "response_schema" in validation_feedback
        assert "{}" in json.dumps(
            writer_client.acompletion.call_args_list[2].args[0].messages[:-1]
        )
        if responses[0] == _candidate("first"):
            assert "Include the ticket ID." in judge_feedback
        else:
            assert judge_feedback == ""


def test_retry_keeps_judge_feedback_until_a_new_verdict() -> None:
    writer, writer_client = _facade(
        "writer",
        [
            _candidate("first"),
            "not JSON",
            "{}",
            _candidate("second"),
            _candidate("fixed"),
        ],
    )
    judge, judge_client = _facade(
        "judge", [_verdict(0), _verdict(0, "Name the service."), _verdict(1)]
    )
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=4
        ),
    )
    row = _run(column, {"writer": writer, "judge": judge})
    prompts = _user_prompts(writer_client)
    feedbacks = [prompt.removeprefix(prompts[0]) for prompt in prompts[1:]]
    for index, (feedback, invalid) in enumerate(
        zip(feedbacks[1:3], ["not JSON", "{}"], strict=True), start=2
    ):
        retained_judge, latest_validation = feedback.split(
            "\n\nRevise the previous candidate to fix these validation errors.\n"
        )
        assert retained_judge == feedbacks[0]
        assert latest_validation.startswith("Validation feedback:\n")
        assert invalid in json.dumps(
            writer_client.acompletion.call_args_list[index].args[0].messages[:-1]
        )
    candidate, scores = feedbacks[3].split("\nFailed judge criteria:\n")
    assert json.loads(candidate.split("Previous candidate:\n", 1)[1]) == {
        "text": "second"
    }
    assert json.loads(scores) == {
        "quality": {
            "actionable": {
                "score": 0,
                "reasoning": "Name the service.",
                "description": "Clear action and ticket ID.",
                "min_score": 1,
            }
        }
    }
    assert row["request"] == {"text": "fixed"}
    assert row["request__attempts"] == writer_client.acompletion.call_count == 5
    assert judge_client.acompletion.call_count == 3


def test_ten_row_pipeline_recovers_three_and_filters_two(
    tmp_path: Path, monkeypatch
) -> None:
    calls = Counter()
    run_config = dd.RunConfig(
        buffer_size=10,
        max_conversation_correction_steps=2,
        max_conversation_restarts=0,
    )

    async def completion(self, messages, **kwargs):
        prompt = json.dumps([message.to_dict() for message in messages])
        ticket = next((f"INC-{i}" for i in range(10) if f"INC-{i}" in prompt), None)
        if ticket is None:
            return ChatCompletionResponse(message=AssistantMessage(content="OK"))
        index = int(ticket.split("-")[1])
        calls[self.model_alias, ticket] += 1
        if self.model_alias == "writer":
            content = (
                "fixed"
                if index < 5 or (index < 8 and "Previous candidate:" in prompt)
                else "needs work"
            )
            content = _candidate(content)
            if index == 5 and calls[self.model_alias, ticket] == 2:
                content = "{}"
        elif self.model_alias == "judge":
            content = _verdict(int("fixed" in prompt))
        else:
            content = json.dumps(
                {"decision": {"score": "acceptable", "reasoning": "Clear request."}}
            )
        return ChatCompletionResponse(message=AssistantMessage(content=content))

    # Offline model boundary: fixed responses exercise real generation, repair, filtering, and serialization without inference requests. Replace with an explicit client seam if this boundary is refactored.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(ModelFacade, "acompletion", completion)
    seed = tmp_path / "seed.parquet"
    pd.DataFrame(
        {"ticket": [f"INC-{i}" for i in range(10)], "policy": ["Preserve the ID."] * 10}
    ).to_parquet(seed)
    builder = dd.DataDesignerConfigBuilder(
        model_configs=[
            dd.ModelConfig(alias=alias, model=alias, provider="test")
            for alias in ("writer", "judge", "editor")
        ]
    ).with_seed_dataset(
        dd.LocalFileSeedSource(path=str(seed)),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )
    builder.add_column(
        LLMStructuredColumnWithFeedback(
            run_config=run_config,
            **_generation(with_trace=dd.TraceType.ALL_MESSAGES),
            judges=[
                JudgeFeedback(
                    column=_judge(with_trace=dd.TraceType.ALL_MESSAGES),
                    min_scores={"actionable": 1},
                ),
                JudgeFeedback(
                    column=_decision_judge().model_copy(
                        update={
                            "name": "style",
                            "model_alias": "editor",
                            "with_trace": dd.TraceType.ALL_MESSAGES,
                        }
                    ),
                    allowed_values={"decision": ["pass", "acceptable"]},
                ),
            ],
        )
    )
    builder.add_column(
        dd.ExpressionColumnConfig(
            name="passed", expr="{{ quality.actionable.score }}", dtype="int"
        )
    )
    builder.add_column(
        dd.ExpressionColumnConfig(name="request_text", expr="{{ request.text }}")
    )
    builder.add_column(
        dd.ExpressionColumnConfig(
            name="style_passed",
            expr="{{ style.decision.score in ['pass', 'acceptable'] }}",
            dtype="bool",
        )
    )
    for name in ("request", "quality", "style"):
        builder.add_column(
            dd.ExpressionColumnConfig(
                name=f"{name}_trace_length",
                expr=f"{{{{ {name}__trace | length }}}}",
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
    designer.set_run_config(run_config)
    result = designer.create(builder, num_records=10, dataset_name="judged-pipeline")
    dataset = result.load_dataset()

    assert Counter(dataset["request__attempts"]) == {1: 5, 2: 2, 3: 3}
    assert dataset["passed"].sum() == 8
    assert (dataset["request_text"] == "fixed").sum() == 8
    assert dataset["style_passed"].all()
    assert sum(calls.values()) == 52
    assert dataset["request_trace_length"].eq(2 * dataset["request__attempts"]).all()
    assert set(dataset["quality_trace_length"]) == {2}
    for name in ("request", "quality", "style"):
        assert all(
            trace[-1]["role"] == "assistant" for trace in dataset[f"{name}__trace"]
        )
    accepted = apply_stage_filter(
        stage_dataset_path=result.artifact_storage.base_dataset_path,
        stage_name="judged-pipeline",
        criteria=(
            StageFilterCriterion(
                name="actionable",
                path="quality.actionable.score",
                min_score=1.0,
                explanation_path="quality.actionable.reasoning",
            ),
        ),
    )
    accepted_rows = pd.read_parquet(accepted)
    assert len(accepted_rows) == 8
    assert {"request__trace", "quality__trace", "style__trace"} <= set(
        accepted_rows.columns
    )
    rejected = pd.read_parquet(accepted.parent / "rejected.parquet")
    assert len(rejected) == 2
    assert set(rejected["request__attempts"]) == {3}


class _MaintenanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_hour: int
    end_hour: int
    text: str

    @field_validator("start_hour", mode="before")
    @classmethod
    def _parse_start(cls, value):
        return (
            int(value[:-3])
            if isinstance(value, str) and value.endswith(":00")
            else value
        )

    @field_validator("text")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must describe the maintenance action")
        return value.strip()

    @model_validator(mode="after")
    def _check_window(self):
        if self.end_hour <= self.start_hour:
            raise ValueError("end_hour must be after start_hour")
        return self


def _maintenance(start=9, end=10, text="Restart the billing service.", **extra) -> str:
    return json.dumps(dict(start_hour=start, end_hour=end, text=text, **extra))


def _validated_column(
    model=_MaintenanceRequest, feedback=None, run_config=None, **options
):
    return LLMStructuredColumnWithFeedback(
        name="request",
        model_alias="writer",
        prompt="Plan maintenance for {{ ticket }}.",
        generation_schema=model,
        with_trace=dd.TraceType.ALL_MESSAGES,
        judges=[
            feedback
            or JudgeFeedback(
                column=_judge(with_trace=dd.TraceType.ALL_MESSAGES),
                min_scores={"actionable": 1},
            )
        ],
        run_config=run_config
        or dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=2
        ),
        **options,
    )


@pytest.mark.parametrize(
    "invalid, feedback",
    [
        ("not JSON", "No parsable JSON"),
        ("{}", "start_hour"),
        (_maintenance(start=10, end=9), "end_hour must be after start_hour"),
        (_maintenance(text="  "), "text must describe the maintenance action"),
        (_maintenance(unexpected="must not be pruned"), "unexpected"),
    ],
)
def test_pydantic_errors_are_repaired_before_judging(
    invalid: str, feedback: str
) -> None:
    writer, writer_client = _facade(
        "writer", [invalid, _maintenance(text="  Restart billing.  ")]
    )
    judge, judge_client = _facade("judge", [_verdict(1)])
    row = _run(_validated_column(), {"writer": writer, "judge": judge})

    assert writer_client.acompletion.call_count == 2
    assert judge_client.acompletion.call_count == 1
    assert row["request__attempts"] == 2
    assert row["request"]["text"] == "Restart billing."
    assert feedback in json.dumps(row["request__trace"][-2]["content"])
    prompt = json.dumps(judge_client.acompletion.call_args.args[0].messages)
    assert "Restart billing." in prompt
    assert "  Restart billing.  " not in prompt


def test_before_validators_receive_the_unpruned_decoded_object() -> None:
    writer, writer_client = _facade("writer", [_maintenance(start="09:00")])
    judge, judge_client = _facade("judge", [_verdict(1)])
    row = _run(_validated_column(), {"writer": writer, "judge": judge})
    assert row["request"]["start_hour"] == 9
    assert (
        writer_client.acompletion.call_count == judge_client.acompletion.call_count == 1
    )


@pytest.mark.parametrize("corrections,restarts", [(0, 0), (1, 0), (1, 1)])
def test_exhausted_pydantic_repair_never_calls_a_judge(
    corrections: int, restarts: int
) -> None:
    column = _validated_column()
    column.generator_params.run_config = dd.RunConfig(
        max_conversation_correction_steps=corrections,
        max_conversation_restarts=restarts,
    )
    attempts = (corrections + 1) * (restarts + 1)
    writer, writer_client = _facade(
        "writer", [_maintenance(start=10, end=9)] * attempts
    )
    judge, judge_client = _facade("judge", [])
    with pytest.raises(
        ModelGenerationValidationFailureError, match="end_hour must be after start_hour"
    ):
        _run(column, {"writer": writer, "judge": judge})
    assert writer_client.acompletion.call_count == attempts
    assert judge_client.acompletion.call_count == 0


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError])
def test_validator_exceptions_follow_DD_parser_retries(error_type) -> None:
    class BrokenRequest(_MaintenanceRequest):
        @field_validator("text")
        @classmethod
        def _fail(cls, value):
            raise error_type("validator implementation failed")

    writer, writer_client = _facade("writer", [_maintenance()] * 3)
    judge, judge_client = _facade("judge", [])
    with pytest.raises(
        ModelGenerationValidationFailureError, match="validator implementation failed"
    ):
        _run(_validated_column(BrokenRequest), {"writer": writer, "judge": judge})
    assert writer_client.acompletion.call_count == 3
    assert judge_client.acompletion.call_count == 0


def test_judge_exhaustion_returns_the_final_validated_candidate() -> None:
    writer, _ = _facade("writer", [_maintenance(text="  Restart billing.  ")] * 3)
    judge, judge_client = _facade("judge", [_verdict(0)] * 3)
    row = _run(_validated_column(), {"writer": writer, "judge": judge})
    assert row["request__attempts"] == judge_client.acompletion.call_count == 3
    assert row["request"]["text"] == "Restart billing."
    assert row["quality"]["actionable"]["score"] == 0
    _MaintenanceRequest.model_validate(row["request"])


@pytest.mark.parametrize("final_valid", [True, False])
def test_pydantic_and_judge_feedback_share_exhaustion_budget(final_valid: bool) -> None:
    invalid = _maintenance(start=10, end=9)
    writer, writer_client = _facade(
        "writer",
        [
            _maintenance(),
            invalid,
            _maintenance(text="Final request.") if final_valid else invalid,
        ],
    )
    judge, judge_client = _facade("judge", [_verdict(0), _verdict(0)])
    column = _validated_column()
    if final_valid:
        row = _run(column, {"writer": writer, "judge": judge})
        assert row["request__attempts"] == 3
        assert row["request"]["text"] == "Final request."
        assert row["quality"]["actionable"]["score"] == 0
    else:
        with pytest.raises(ModelGenerationValidationFailureError):
            _run(column, {"writer": writer, "judge": judge})
    assert writer_client.acompletion.call_count == 3
    assert judge_client.acompletion.call_count == (2 if final_valid else 1)


@pytest.mark.parametrize("finalize", [False, True])
def test_pipeline_revalidates_after_judge_feedback(
    tmp_path: Path, monkeypatch, finalize
) -> None:
    responses = iter(
        [
            _maintenance(start=10, end=9),
            _maintenance(text="  Do it.  "),
            _maintenance(start=10, end=9, text="Restart billing."),
            _maintenance(text="  Restart the billing service.  "),
        ]
    )
    events = []

    async def completion(self, messages, **kwargs):
        prompt = json.dumps([message.to_dict() for message in messages])
        events.append(self.model_alias)
        if self.model_alias == "writer":
            content = next(responses)
            if events.count("writer") == 3:
                assert "Name the service and action." in prompt
                assert "Do it." in prompt
            if events.count("writer") == 4:
                assert "Name the service and action." in prompt
                assert "Restart billing." in prompt
                assert "end_hour must be after start_hour" in prompt
        else:
            assert "  Do it.  " not in prompt
            content = json.dumps(
                {
                    "decision": {
                        "score": "acceptable"
                        if "Restart the billing service." in prompt
                        else "reject",
                        "reasoning": "Name the service and action.",
                    }
                }
            )
        return ChatCompletionResponse(message=AssistantMessage(content=content))

    # Offline model boundary: fixed responses exercise real generation, repair, filtering, and serialization without inference requests. Replace with an explicit client seam if this boundary is refactored.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(ModelFacade, "acompletion", completion)
    seed = tmp_path / "maintenance.parquet"
    pd.DataFrame(
        {"ticket": ["INC-42"], "policy": ["Name the service and action."]}
    ).to_parquet(seed)
    builder = dd.DataDesignerConfigBuilder(
        model_configs=[
            dd.ModelConfig(
                alias=alias, model=alias, provider="test", skip_health_check=True
            )
            for alias in ("writer", "judge")
        ]
    ).with_seed_dataset(
        dd.LocalFileSeedSource(path=str(seed)),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )
    column = _validated_column(
        feedback=JudgeFeedback(
            column=_decision_judge().model_copy(
                update={"with_trace": dd.TraceType.ALL_MESSAGES}
            ),
            allowed_values={"decision": ["pass", "acceptable"]},
        ),
        run_config=dd.RunConfig(
            max_conversation_correction_steps=3, max_conversation_restarts=5
        ),
        finalizer=_finalize_stored_request if finalize else None,
    )
    builder.add_column(column)
    builder.add_column(
        dd.ExpressionColumnConfig(
            name="stored_value",
            expr="{{ request.request_id }}" if finalize else "{{ request.end_hour }}",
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
    result = designer.create(builder, num_records=1, dataset_name="maintenance")
    row = result.load_dataset().iloc[0]

    assert events == ["writer", "writer", "judge", "writer", "writer", "judge"]
    assert row["request__attempts"] == 4
    assert row["request"] == {
        **({"request_id": "INC-42"} if finalize else {"start_hour": 9, "end_hour": 10}),
        "text": "Restart the billing service.",
    }
    assert row["stored_value"] == ("INC-42" if finalize else "10")
    assert row["quality"]["decision"]["score"] == "acceptable"
    assert len(row["request__trace"]) == 8
    assert "end_hour must be after start_hour" in json.dumps(
        row["request__trace"][-2]["content"]
    )
    assert len(row["quality__trace"]) == 2


def test_pydantic_feedback_can_run_without_judges() -> None:
    writer, client = _facade("writer", [_maintenance(start=10, end=9), _maintenance()])
    column = LLMStructuredColumnWithFeedback(
        name="request",
        model_alias="writer",
        prompt="Plan maintenance for {{ ticket }}.",
        generation_schema=_MaintenanceRequest,
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=1
        ),
    )
    row = _run(column, {"writer": writer})
    assert row["request__attempts"] == client.acompletion.call_count == 2
    assert row["request"]["end_hour"] == 10
    assert "end_hour must be after start_hour" in json.dumps(
        client.acompletion.call_args.args[0].messages
    )
    assert column.get_model_aliases() == ["writer"]


class _StoredRequest(BaseModel):
    request_id: str
    text: str

    @classmethod
    def from_generated(
        cls, generated: _MaintenanceRequest, *, request_id: str = "INC-42"
    ) -> "_StoredRequest":
        if generated.end_hour - generated.start_hour > 2:
            raise ValueError("maintenance must fit within two hours")
        return cls(request_id=request_id, text=generated.text)


class _RequestFinalizer:
    def __init__(self, request_id: str):
        self.request_id = request_id

    def __call__(self, generated: _MaintenanceRequest, context: dict) -> _StoredRequest:
        return _StoredRequest.from_generated(generated, request_id=self.request_id)


def _finalize_stored_request(
    generated: _MaintenanceRequest, context: dict, *, request_id: str = "INC-42"
) -> _StoredRequest:
    return _StoredRequest.from_generated(generated, request_id=request_id)


def _finalized_column(
    finalizer=_finalize_stored_request,
    retries=3,
    judges=True,
    finalizer_required_columns=None,
):
    return LLMStructuredColumnWithFeedback(
        name="request",
        model_alias="writer",
        prompt="Plan maintenance for {{ ticket }}.",
        generation_schema=_MaintenanceRequest,
        finalizer=finalizer,
        finalizer_required_columns=finalizer_required_columns,
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})]
        if judges
        else None,
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=retries
        ),
        with_trace=dd.TraceType.ALL_MESSAGES,
    )


def test_finalization_validation_and_judging_share_one_budget() -> None:
    writer, writer_client = _facade(
        "writer",
        [
            _maintenance(end=15),
            _maintenance(text="First candidate."),
            _maintenance(start=10, end=9),
            _maintenance(text="  Final candidate.  "),
        ],
    )
    judge, judge_client = _facade("judge", [_verdict(0), _verdict(1)])
    row = _run(_finalized_column(), {"writer": writer, "judge": judge})
    assert row["request"] == {"request_id": "INC-42", "text": "Final candidate."}
    assert row["request__attempts"] == writer_client.acompletion.call_count == 4
    assert judge_client.acompletion.call_count == 2
    first_repair = json.dumps(
        writer_client.acompletion.call_args_list[1].args[0].messages
    )
    assert "maintenance must fit within two hours" in first_repair
    judge_repair = json.dumps(
        writer_client.acompletion.call_args_list[2].args[0].messages
    )
    assert all(
        text in judge_repair for text in ("request_id", "Include the ticket ID.")
    )
    final_repair = json.dumps(writer_client.acompletion.call_args.args[0].messages)
    assert "request_id" in final_repair
    assert "Include the ticket ID." in final_repair
    assert "end_hour must be after start_hour" in final_repair
    assert "Final candidate." in json.dumps(
        judge_client.acompletion.call_args.args[0].messages
    )


@pytest.mark.parametrize("retries", [0, 2])
def test_finalizer_exhaustion_follows_the_DD_error_path(retries) -> None:
    writer, client = _facade("writer", [_maintenance(end=15)] * (retries + 1))
    judge, judge_client = _facade("judge", [])
    with pytest.raises(ModelGenerationValidationFailureError, match="within two hours"):
        _run(_finalized_column(retries=retries), {"writer": writer, "judge": judge})
    assert client.acompletion.call_count == retries + 1
    assert judge_client.acompletion.call_count == 0


def test_judge_exhaustion_retains_the_finalized_candidate() -> None:
    writer, client = _facade("writer", [_maintenance()] * 2)
    judge, judge_client = _facade("judge", [_verdict(0)] * 2)
    row = _run(_finalized_column(retries=1), {"writer": writer, "judge": judge})
    assert row["request"]["request_id"] == "INC-42"
    assert row["quality"]["actionable"]["score"] == 0
    assert row["request__attempts"] == client.acompletion.call_count == 2
    assert judge_client.acompletion.call_count == 2


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError])
def test_finalizer_programming_errors_escape_without_retry(error_type) -> None:
    def fail(generated, context):
        raise error_type("finalizer implementation failed")

    writer, client = _facade("writer", [_maintenance()])
    with pytest.raises(error_type, match="finalizer implementation failed"):
        _run(_finalized_column(fail, judges=False), {"writer": writer})
    assert client.acompletion.call_count == 1


def test_finalizer_must_return_a_pydantic_model() -> None:
    writer, client = _facade("writer", [_maintenance()])
    with pytest.raises(TypeError, match="must return a Pydantic model"):
        _run(
            _finalized_column(lambda value, context: value.model_dump(), judges=False),
            {"writer": writer},
        )
    assert client.acompletion.call_count == 1


@pytest.mark.parametrize("kind", ["function", "partial", "callable"])
def test_async_finalizer_repairs_with_raw_response_feedback(kind) -> None:
    async def finalize(generated, context, *, request_id="INC-42"):
        await asyncio.sleep(0)
        assert generated.text == generated.text.strip()
        assert context == {"ticket": "INC-42"}
        return _StoredRequest.from_generated(generated, request_id=request_id)

    class AsyncFinalizer:
        async def __call__(self, generated, context):
            return await finalize(generated, context)

    finalizer = {
        "function": finalize,
        "partial": partial(finalize, request_id="INC-42"),
        "callable": AsyncFinalizer(),
    }[kind]
    raw = f"```json\n{_maintenance(end=15, text='  Draft.  ')}\n```"
    writer, client = _facade("writer", [raw, _maintenance()])
    judge, judge_client = _facade("judge", [_verdict(1)])
    row = _run(
        _finalized_column(finalizer, retries=1, finalizer_required_columns=["ticket"]),
        {"writer": writer, "judge": judge},
    )

    assert row["request"] == {
        "request_id": "INC-42",
        "text": "Restart the billing service.",
    }
    assert row["request__attempts"] == client.acompletion.call_count == 2
    assert judge_client.acompletion.call_count == 1
    assert (
        raw
        in client.acompletion.call_args_list[1]
        .args[0]
        .messages[1]["content"][0]["text"]
    )
    assert "maintenance must fit within two hours" in _user_prompts(client)[1]


def test_sync_finalizer_leaves_the_event_loop_available() -> None:
    async def exercise():
        loop = asyncio.get_running_loop()
        loop_thread = get_ident()
        progressed = Event()

        def finalize(generated, context):
            assert get_ident() != loop_thread
            loop.call_soon_threadsafe(progressed.set)
            assert progressed.wait(timeout=2)
            return _StoredRequest.from_generated(generated)

        writer, client = _facade("writer", [_maintenance()])
        column = _finalized_column(finalize, judges=False)
        row = await column.generator_function(
            {"ticket": "INC-42"}, column.generator_params, {"writer": writer}
        )
        assert row["request"]["request_id"] == "INC-42"
        assert client.acompletion.call_count == 1

    asyncio.run(exercise())


def test_finalization_can_run_without_judges_and_has_serialized_metadata() -> None:
    writer, client = _facade("writer", [_maintenance()])
    column = _finalized_column(judges=False)
    row = _run(column, {"writer": writer})
    assert row["request"]["request_id"] == "INC-42"
    assert row["request__attempts"] == client.acompletion.call_count == 1
    assert column.model_dump(mode="json")["generator_params"]["finalizer"].endswith(
        ":_finalize_stored_request"
    )


@pytest.mark.parametrize(
    "finalizer, expected_name",
    [
        pytest.param(
            partial(_finalize_stored_request, request_id="INC-99"),
            "_finalize_stored_request",
            id="partial",
        ),
        pytest.param(
            _RequestFinalizer("INC-99"), "_RequestFinalizer", id="callable-instance"
        ),
    ],
)
def test_contextual_finalizers_generate_and_serialize(finalizer, expected_name) -> None:
    column = _finalized_column(finalizer, judges=False)
    metadata = column.model_dump(mode="json")["generator_params"]["finalizer"]
    assert metadata == f"{__name__}:{expected_name}"

    writer, client = _facade("writer", [_maintenance()])
    row = _run(column, {"writer": writer})
    assert row["request"] == {
        "request_id": "INC-99",
        "text": "Restart the billing service.",
    }
    assert client.acompletion.call_count == 1


def test_finalizer_context_defaults_to_an_empty_dictionary() -> None:
    contexts = []

    def finalize(generated, context):
        contexts.append(context)
        return generated

    column = LLMStructuredColumnWithFeedback(
        **_generation(finalizer=finalize),
        run_config=dd.RunConfig(
            max_conversation_restarts=0,
        ),
    )
    writer, _ = _facade("writer", [_candidate("Restart billing.")])
    row = _run(column, {"writer": writer})
    assert contexts == [{}]
    assert row["request"] == {"text": "Restart billing."}


@pytest.mark.parametrize("undeclared", ["ticket", "policy"])
def test_finalizer_cannot_read_undeclared_prompt_or_judge_inputs(undeclared) -> None:
    def finalize(generated, context):
        return _Request(text=context[undeclared])

    column = LLMStructuredColumnWithFeedback(
        **_generation(finalizer=finalize),
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=3
        ),
    )
    writer, writer_client = _facade("writer", [_candidate("Restart billing.")])
    judge, judge_client = _facade("judge", [_verdict(1)])
    with pytest.raises(KeyError, match=undeclared):
        _run(column, {"writer": writer, "judge": judge})
    assert writer_client.acompletion.call_count == 1
    assert judge_client.acompletion.call_count == 0


def test_finalizer_inputs_supplement_prompt_and_judge_dependencies() -> None:
    column = LLMStructuredColumnWithFeedback(
        **_generation(),
        finalizer_required_columns=[
            "sampled_request_id",
            "ticket",
            "sampled_request_id",
        ],
        judges=[JudgeFeedback(column=_judge(), min_scores={"actionable": 1})],
        run_config=dd.RunConfig(
            max_conversation_restarts=0,
        ),
    )
    assert column.required_columns == ["policy", "sampled_request_id", "ticket"]
    assert (
        "sampled_request_id"
        in column.model_dump(mode="json")["generator_params"][
            "finalizer_required_columns"
        ]
    )


@pytest.mark.parametrize(
    "dependency",
    ["request", "quality", "request__attempts", "request__trace", "quality__trace"],
)
def test_finalizer_inputs_cannot_depend_on_feedback_outputs(dependency) -> None:
    with pytest.raises(ValueError, match="must not depend on their outputs"):
        LLMStructuredColumnWithFeedback(
            **_generation(with_trace=dd.TraceType.ALL_MESSAGES),
            finalizer_required_columns=[dependency],
            judges=[
                JudgeFeedback(
                    column=_judge(with_trace=dd.TraceType.ALL_MESSAGES),
                    min_scores={"actionable": 1},
                )
            ],
            run_config=dd.RunConfig(
                max_conversation_restarts=0,
            ),
        )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_finalizer_receives_independent_declared_context_each_attempt(
    asynchronous,
) -> None:
    def finalize(generated, context):
        assert set(context) == {"metadata", "limits"}
        request_id = context["metadata"].pop("request_id")
        limit = context["limits"].pop("max_hours")
        if generated.end_hour - generated.start_hour > limit:
            raise ValueError(
                f"maintenance must fit within {limit} hours for {request_id}"
            )
        return _StoredRequest(request_id=request_id, text=generated.text)

    async def async_finalize(generated, context):
        await asyncio.sleep(0)
        return finalize(generated, context)

    column = LLMStructuredColumnWithFeedback(
        name="request",
        model_alias="writer",
        prompt="Plan maintenance for {{ ticket }}.",
        generation_schema=_MaintenanceRequest,
        finalizer=async_finalize if asynchronous else finalize,
        finalizer_required_columns=["metadata", "limits"],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=1
        ),
    )
    writer, client = _facade("writer", [_maintenance(end=15), _maintenance()])
    source = {
        "ticket": "INC-99",
        "metadata": {"request_id": "INC-99"},
        "limits": {"max_hours": 2},
    }
    row = asyncio.run(
        column.generator_function(source, column.generator_params, {"writer": writer})
    )
    assert row["request"] == {
        "request_id": "INC-99",
        "text": "Restart the billing service.",
    }
    assert row["request__attempts"] == client.acompletion.call_count == 2
    assert "maintenance must fit within 2 hours for INC-99" in _user_prompts(client)[1]
    assert row["limits"] == source["limits"] == {"max_hours": 2}
    assert source["metadata"] == {"request_id": "INC-99"}


def test_pipeline_finalizes_tasks_from_declared_row_inputs(
    tmp_path, monkeypatch
) -> None:
    reference = json.loads(
        (Path(__file__).parents[2] / "fixtures/task_blueprint_quality.json").read_text()
    )[0]
    blueprint = TaskBlueprint.model_validate(reference["blueprint"])
    generated = GeneratedTask(
        steps=[
            GeneratedTaskStep(
                name=step["name"],
                user_turns=step["workload"]["user_turns"],
            )
            for index, step in enumerate(reference["dataset_task"]["steps"])
        ]
    )
    attempts = Counter()
    judge_titles = []

    async def completion(self, messages, **kwargs):
        prompt = json.dumps([message.to_dict() for message in messages])
        if self.model_alias == "writer":
            ticket = "INC-42" if "INC-42" in prompt else "INC-99"
            attempts[ticket] += 1
            candidate = generated
            if attempts[ticket] == 1:
                candidate = generated.model_copy(update={"steps": generated.steps[:1]})
            else:
                assert "Expected 3 steps; got 1." in prompt
            content = candidate.model_dump_json()
        else:
            title = next(title for title in titles if title in prompt)
            judge_titles.append(title)
            assert "with 3 steps" in prompt
            content = _verdict(1)
        return ChatCompletionResponse(message=AssistantMessage(content=content))

    def finalize(generated: GeneratedTask, context: dict) -> DatasetTask:
        assert set(context) == {"blueprint", "ticket"}
        plan = TaskBlueprint.model_validate(context["blueprint"])
        context["blueprint"]["title"] = "Only changed in the finalizer copy"
        if len(generated.steps) != len(plan.step_briefs):
            raise ValueError(
                f"Expected {len(plan.step_briefs)} steps; got {len(generated.steps)}."
            )
        return DatasetTask.from_generated(
            generated,
            title=plan.title,
            description=plan.description,
            stressors=plan.stressors,
        )

    # Offline model boundary: fixed responses exercise real generation, repair, filtering, and serialization without inference requests. Replace with an explicit client seam if this boundary is refactored.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(ModelFacade, "acompletion", completion)
    titles = [blueprint.title, "Follow-up database recovery"]
    seed = tmp_path / "task-inputs.parquet"
    pd.DataFrame(
        {
            "ticket": ["INC-42", "INC-99"],
            "blueprint": [
                blueprint.model_copy(update={"title": title}).model_dump(mode="json")
                for title in titles
            ],
        }
    ).to_parquet(seed, index=False)
    original = seed.read_bytes()
    column = LLMStructuredColumnWithFeedback(
        name="dataset_task",
        model_alias="writer",
        prompt="Write task steps for {{ ticket }}.",
        generation_schema=GeneratedTask,
        finalizer=finalize,
        finalizer_required_columns=["blueprint", "ticket"],
        judges=[
            JudgeFeedback(
                column=_judge().model_copy(
                    update={
                        "prompt": "Judge {{ dataset_task.title }} with {{ dataset_task.steps | length }} steps.",
                        "with_trace": dd.TraceType.ALL_MESSAGES,
                    }
                ),
                min_scores={"actionable": 1},
            )
        ],
        run_config=dd.RunConfig(
            max_conversation_restarts=0, max_conversation_correction_steps=1
        ),
        with_trace=dd.TraceType.ALL_MESSAGES,
    )
    builder = dd.DataDesignerConfigBuilder(
        model_configs=[
            dd.ModelConfig(
                alias=alias, model=alias, provider="test", skip_health_check=True
            )
            for alias in ("writer", "judge")
        ]
    ).with_seed_dataset(dd.LocalFileSeedSource(path=str(seed)))
    builder.add_column(column)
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
    result = designer.create(builder, num_records=2, dataset_name="finalized-tasks")
    records = result.load_dataset().to_dict("records")
    assert attempts == {"INC-42": 2, "INC-99": 2}
    assert sorted(judge_titles) == sorted(titles)
    for row in records:
        index = 0 if row["ticket"] == "INC-42" else 1
        task = DatasetTask.model_validate(row["dataset_task"])
        stored_plan = TaskBlueprint.model_validate(row["blueprint"])
        assert task.title == stored_plan.title == titles[index]
        assert task.description == blueprint.description
        assert task.stressors == blueprint.stressors
        assert len(task.steps) == 3
        assert row["dataset_task__attempts"] == 2
        assert row["quality"]["actionable"]["score"] == 1
        for name in ("dataset_task", "quality"):
            assert row[f"{name}__trace"][-1]["role"] == "assistant"
    assert seed.read_bytes() == original


def test_render_decoded_inputs_and_candidate_strings_without_changing_output(
    tmp_path: Path,
) -> None:
    candidates = [json.dumps({"action": action}) for action in ("draft", "fixed")]
    writer, writer_client = _facade("writer", [_candidate(text) for text in candidates])
    judge, judge_client = _facade("judge", [_verdict(0), _verdict(1)])
    second_judge, second_client = _facade("second_judge", [_verdict(1), _verdict(1)])
    judge_column = _judge(with_trace=dd.TraceType.ALL_MESSAGES).model_copy(
        update={
            "prompt": "Judge string={{ request.text is string }} {{ request.text }} for {{ ticket.id }} / {{ policy.instructions }}.",
            "system_prompt": "Judge system string={{ request.text is string }} {{ request.text }} / {{ ticket.id }}.",
        }
    )
    column = LLMStructuredColumnWithFeedback(
        **(
            _generation(with_trace=dd.TraceType.ALL_MESSAGES)
            | {
                "prompt": "Write {{ ticket.id }} / {{ policy.instructions }}.",
                "system_prompt": "Writer system {{ ticket.id }} / {{ policy.instructions }}.",
            }
        ),
        run_config=dd.RunConfig(max_conversation_correction_steps=1),
        judges=[
            JudgeFeedback(column=judge_column, min_scores={"actionable": 1}),
            JudgeFeedback(
                column=judge_column.model_copy(
                    update={"name": "second_quality", "model_alias": "second_judge"}
                ),
                min_scores={"actionable": 1},
            ),
        ],
    )
    inputs = {
        "ticket": {"id": "INC-42"},
        "policy": {"instructions": "Preserve the ID."},
        "count": "42",
        "upstream__trace": [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": '{"value": 1}'}],
            }
        ],
    }
    row = asyncio.run(
        column.generator_function(
            dict(inputs),
            column.generator_params,
            {"writer": writer, "judge": judge, "second_judge": second_judge},
        )
    )

    for name, value in inputs.items():
        assert row[name] == value
    assert row["request"] == {"text": candidates[-1]}
    assert row["request__attempts"] == 2
    for prompt, call in zip(
        _user_prompts(writer_client),
        writer_client.acompletion.call_args_list,
        strict=True,
    ):
        assert "Write INC-42 / Preserve the ID." in json.dumps(call.args[0].messages)
        assert "Writer system INC-42 / Preserve the ID." in json.dumps(
            call.args[0].messages[0]["content"]
        )
    for client in (judge_client, second_client):
        for candidate, prompt, call in zip(
            candidates,
            _user_prompts(client),
            client.acompletion.call_args_list,
            strict=True,
        ):
            assert (
                f"Judge string=True {candidate} for INC-42 / Preserve the ID." in prompt
            )
            content = call.args[0].messages[0]["content"]
            system = (
                content
                if isinstance(content, str)
                else "".join(block["text"] for block in content)
            )
            assert f"Judge system string=True {candidate} / INC-42." in system

    output = tmp_path / "feedback.parquet"
    pd.DataFrame([row]).to_parquet(output)
    stored = pd.read_parquet(output).iloc[0]
    assert stored["ticket"] == inputs["ticket"]
    assert stored["count"] == "42"
    for name, content in (
        ("upstream", '{"value": 1}'),
        ("request", _candidate(candidates[-1])),
        ("quality", _verdict(1)),
        ("second_quality", _verdict(1)),
    ):
        assert stored[f"{name}__trace"][-1]["content"][0]["text"] == content
