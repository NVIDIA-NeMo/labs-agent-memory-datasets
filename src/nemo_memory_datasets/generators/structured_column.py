# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate generation with shared validation and native LLM judge feedback."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
from copy import deepcopy
from functools import partial
from inspect import isawaitable
from typing import Annotated, Any, Self, TypeVar

import data_designer.config as dd
from data_designer.config.errors import InvalidConfigError
from data_designer.config.utils.io_helpers import serialize_data
from data_designer.config.utils.storage_schema import compile_json_storage_schema
from data_designer.engine.column_generators.utils.prompt_renderer import (
    PromptType,
    RecordBasedPromptRenderer,
    create_response_recipe,
)
from data_designer.engine.models.facade import ModelFacade
from data_designer.engine.models.recipes.base import ResponseRecipe
from data_designer.engine.models.recipes.response_recipes import (
    PydanticResponseRecipe,
    TextResponseRecipe,
)
from data_designer.engine.models.utils import ChatMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from nemo_memory_datasets.generators.generation import (
    Conversation,
    Trace,
    _complete_and_parse,
    _run_feedback_loop,
    _validation_failure,
)

GeneratedT = TypeVar("GeneratedT", bound=BaseModel)


class _LogicalPydanticRecipe(PydanticResponseRecipe):
    """Keep storage annotations out of the model-facing JSON Schema.

    These annotations control persistence, not response format. Retain the
    original Pydantic model for parsing and validation.
    """

    @property
    def schema(self) -> str:
        schema, paths = compile_json_storage_schema(self.data_type.model_json_schema())
        # Storage declarations must not become instructions to the model.
        return serialize_data(schema) if paths else super().schema


class JudgeFeedback(BaseModel):
    """Pair a native judge column with minimum scores or explicit allowed values."""

    model_config = ConfigDict(extra="forbid")

    column: dd.LLMJudgeColumnConfig
    min_scores: dict[str, FiniteFloat] = Field(default_factory=dict)
    allowed_values: dict[str, list[StrictInt | StrictStr]] = Field(default_factory=dict)

    @field_validator("column")
    @classmethod
    def _validate_column(
        cls, column: dd.LLMJudgeColumnConfig
    ) -> dd.LLMJudgeColumnConfig:
        if column.skip is not None or column.drop:
            raise ValueError("Nested judges must not set skip or drop.")
        if len({score.name for score in column.scores}) != len(column.scores):
            raise ValueError("Judge score names must be unique.")
        return column

    @field_validator("min_scores")
    @classmethod
    def _validate_min_scores(
        cls, min_scores: dict[str, FiniteFloat], info: ValidationInfo
    ) -> dict[str, FiniteFloat]:
        if (column := info.data.get("column")) is None:
            return min_scores
        scores = {score.name: score for score in column.scores}
        for name, minimum in min_scores.items():
            if name not in scores:
                raise ValueError(f"Unknown judge score: {name!r}.")
            options = scores[name].options
            if not options:
                raise ValueError(
                    f"Judge score {name!r} must define at least one option."
                )
            if any(type(option) is not int for option in options):
                raise ValueError(f"Judge score {name!r} must use integer options.")
            maximum = max(int(option) for option in options)
            if minimum > maximum:
                raise ValueError(
                    f"Minimum score for {name!r} ({minimum}) exceeds its maximum available score ({maximum})."
                )
        return min_scores

    @field_validator("allowed_values")
    @classmethod
    def _validate_allowed_values(
        cls,
        allowed_values: dict[str, list[StrictInt | StrictStr]],
        info: ValidationInfo,
    ) -> dict[str, list[StrictInt | StrictStr]]:
        if (column := info.data.get("column")) is None:
            return allowed_values
        scores = {score.name: score for score in column.scores}
        for name, values in allowed_values.items():
            if name not in scores:
                raise ValueError(f"Unknown judge score: {name!r}.")
            if not values:
                raise ValueError(f"Allowed values for {name!r} must not be empty.")
            if any(value not in scores[name].options for value in values):
                raise ValueError(
                    f"Allowed values for {name!r} must match its native DD option keys."
                )
        return allowed_values

    @model_validator(mode="after")
    def _validate_acceptance_rules(self) -> Self:
        if not self.min_scores and not self.allowed_values:
            raise ValueError("At least one acceptance rule is required.")
        overlap = self.min_scores.keys() & self.allowed_values.keys()
        if overlap:
            raise ValueError(
                f"Criteria must use either min_scores or allowed_values, never both: {sorted(overlap)}."
            )
        return self


def _callable_name(function: Callable) -> str:
    while isinstance(function, partial):
        function = function.func
    if not hasattr(function, "__qualname__"):
        function = type(function)
    return f"{function.__module__}:{function.__qualname__}"


_GenerationFunction = Callable[
    ...,
    Awaitable[tuple[BaseModel, Trace | dict[str, Trace]]],
]


class GenerationWithFeedbackConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    generation_function: _GenerationFunction
    required_columns: list[str] = Field(default_factory=list)
    model_aliases: list[str] = Field(default_factory=list)
    judges: list[JudgeFeedback] = Field(default_factory=list)
    run_config: dd.RunConfig
    with_trace: dd.TraceType = dd.TraceType.NONE
    extract_reasoning_content: bool = False
    trace_names: list[Annotated[str, Field(min_length=1)]] | None = None
    with_conversations: bool = False

    @field_serializer("generation_function")
    def _serialize_function(self, function) -> str | None:
        return _callable_name(function) if function is not None else None

    @property
    def side_effect_columns(self) -> list[str]:
        names = (
            [self.name]
            if self.trace_names is None
            else [f"{self.name}__{key}" for key in self.trace_names]
        )
        columns = [f"{self.name}__attempts"]
        if self.with_trace != dd.TraceType.NONE:
            columns.extend(f"{name}__trace" for name in names)
        if self.extract_reasoning_content:
            columns.extend(f"{name}__reasoning_content" for name in names)
        for judge in self.judges:
            columns.extend([judge.column.name, *judge.column.side_effect_columns])
        return columns

    @model_validator(mode="after")
    def _validate_configuration(self) -> Self:
        outputs = [self.name, *self.side_effect_columns]
        if len(outputs) != len(set(outputs)):
            raise ValueError(
                "Generation, judge, and side-effect column names must differ."
            )
        if set(self.required_columns) & set(outputs):
            raise ValueError(
                "Generation and finalizer inputs must not depend on their outputs."
            )
        for judge in self.judges:
            if set(judge.column.required_columns) & (set(outputs) - {self.name}):
                raise ValueError(
                    "Judge prompts must not depend on judge or metadata outputs."
                )
        if any(judge.column.multi_modal_context for judge in self.judges):
            raise ValueError("Feedback columns do not support multi_modal_context.")
        return self


class StructuredGenerationWithFeedbackConfig(GenerationWithFeedbackConfig):
    generation: dd.LLMStructuredColumnConfig
    generation_model: type[BaseModel]
    finalizer: Callable[..., BaseModel | Awaitable[BaseModel]] | None = None
    finalizer_required_columns: list[str] = Field(default_factory=list)

    @field_serializer("finalizer")
    def _serialize_finalizer(self, function) -> str | None:
        return _callable_name(function) if function is not None else None

    @field_serializer("generation_model")
    def _serialize_generation_model(self, model: type[BaseModel] | None) -> dict | None:
        if model is None:
            return None
        return {
            "class": f"{model.__module__}:{model.__qualname__}",
            "schema": model.model_json_schema(),
        }


def LLMStructuredColumnWithFeedback(
    *,
    name: str,
    run_config: dd.RunConfig,
    generation_schema: type[GeneratedT],
    model_alias: str,
    prompt: str,
    judges: list[JudgeFeedback] | None = None,
    finalizer: Callable[[GeneratedT, dict], BaseModel | Awaitable[BaseModel]]
    | None = None,
    finalizer_required_columns: list[str] | None = None,
    **generation_options: Any,
) -> dd.CustomColumnConfig:
    """Generate a Pydantic model with validation and native judge feedback.

    Standard ``LLMStructuredColumnConfig`` fields are accepted and passed
    through to DD's generation config. Its Pydantic response recipe runs custom
    validators. An optional finalizer receives the generated model and a fresh
    copy of only ``finalizer_required_columns`` from logical inputs. It must return a
    validated Pydantic model. Async finalizers are awaited; synchronous
    finalizers run in a worker thread. Expected finalizer ``ValueError`` failures
    provide correction feedback.

    Correction and restart limits come from RunConfig. Each conversation gets
    one initial attempt and the configured corrections. Restarts restore the
    checkpoint and clear current feedback. Parsing, validation, finalization,
    and judge rejections share the complete-candidate budget. Corrections retain prior assistant
    turns and append feedback as user turns. The callback receives the latest
    validation report and any outstanding judge report. Earlier turns remain
    in history. Confirmed truncation failures raise immediately without repair.
    Judges run after deterministic validation. Every configured criterion in
    every judge must pass. Validation exhaustion follows DD's row-generation
    error path. Judge exhaustion retains the final valid candidate and scores
    for filtering. Native trace and reasoning settings apply to the final valid
    candidate. Multimodal input is unsupported.
    """
    generation_config = dd.LLMStructuredColumnConfig(
        name=name,
        model_alias=model_alias,
        prompt=prompt,
        output_format=generation_schema,
        **generation_options,
    ).model_copy(deep=True)
    if generation_config.multi_modal_context:
        raise ValueError("Feedback columns do not support multi_modal_context.")
    finalizer_required_columns = list(finalizer_required_columns or ())

    async def generate_candidate(
        row: dict,
        models: dict[str, ModelFacade],
        feedback: str,
        *,
        conversations: dict[str, Conversation],
    ) -> tuple[BaseModel, Trace]:
        return await _generate_once(
            row,
            models,
            feedback,
            config=generation_config,
            recipe=_LogicalPydanticRecipe(generation_schema),
            finalizer=finalizer,
            finalizer_required_columns=finalizer_required_columns,
            conversation=conversations["candidate"],
        )

    params = StructuredGenerationWithFeedbackConfig(
        name=name,
        generation=generation_config,
        generation_model=generation_schema,
        generation_function=generate_candidate,
        with_conversations=True,
        required_columns=sorted(
            set(generation_config.required_columns) | set(finalizer_required_columns)
        ),
        model_aliases=[model_alias],
        judges=[judge.model_copy(deep=True) for judge in judges or ()],
        run_config=run_config.model_copy(deep=True),
        finalizer=finalizer,
        finalizer_required_columns=finalizer_required_columns,
        with_trace=generation_config.with_trace,
        extract_reasoning_content=generation_config.extract_reasoning_content,
    )
    return _create_generation_with_feedback_column(
        params,
        drop=generation_config.drop,
        skip=generation_config.skip,
        propagate_skip=generation_config.propagate_skip,
        # Custom columns have no output-schema contract. Preserve an explicit
        # field-level declaration by protecting the complete finalized value.
        storage_encoding="json"
        if generation_config.storage_encoding == "json"
        or compile_json_storage_schema(generation_config.output_format)[1]
        else None,
    )


def CustomColumnWithFeedback(
    *,
    name: str,
    generation_function: _GenerationFunction,
    run_config: dd.RunConfig,
    required_columns: list[str] | None = None,
    model_aliases: list[str] | None = None,
    judges: list[JudgeFeedback] | None = None,
    with_trace: dd.TraceType = dd.TraceType.NONE,
    extract_reasoning_content: bool = False,
    trace_names: list[str] | None = None,
    with_conversations: bool = False,
    **column_options: Any,
) -> dd.CustomColumnConfig:
    """Generate a complete custom candidate with validation and judge feedback.

    The async function receives ``(row, models, feedback)`` and returns
    ``(validated_model, traces)`` with traces typed as ``Trace | dict[str, Trace]``.
    ``Trace`` is ``list[ChatMessage]``. Declare its inputs in
    ``required_columns`` and its models in ``model_aliases``. Each attempt gets
    a fresh copy of logical inputs restored by DD. Use ``generate_structured`` for individual calls,
    passing feedback explicitly. Models are native DD facades. Set
    ``with_conversations=True`` to receive a row-local ``conversations`` keyword
    mapping. Pass ``conversation=conversations[key]`` to retain a structured
    child's history across corrections. Ordinary callbacks keep their existing
    three arguments. Custom callbacks own their concurrent tasks. Construct the complete
    Pydantic model before returning. The runner does not repeat its validators.

    ``with_trace`` applies the same native DD retention mode to every history.
    ``extract_reasoning_content=True`` extracts reasoning from every history,
    independently of message retention. A single trace uses ``<name>__trace``
    and ``<name>__reasoning_content``. For named histories, declare their keys
    in ``trace_names`` so DD knows the output columns before execution. Each
    history uses ``<name>__<key>__trace`` and ``<name>__<key>__reasoning_content``.
    Returned history names must match ``trace_names`` when either output is
    enabled. An empty trace produces an empty native message list.

    The shared runner uses the same retry and judging policy as
    ``LLMStructuredColumnWithFeedback``. A failed child call ends the attempt;
    a retry restarts the complete function. Child calls must disable correction
    and restart loops. Parser, Pydantic, and native DD generation validation
    errors provide feedback. Unexpected callback and provider errors propagate.
    """
    params = GenerationWithFeedbackConfig(
        name=name,
        generation_function=generation_function,
        required_columns=sorted(set(required_columns or ())),
        model_aliases=sorted(set(model_aliases or ())),
        judges=[judge.model_copy(deep=True) for judge in judges or ()],
        run_config=run_config.model_copy(deep=True),
        with_trace=with_trace,
        extract_reasoning_content=extract_reasoning_content,
        trace_names=trace_names,
        with_conversations=with_conversations,
    )
    return _create_generation_with_feedback_column(params, **column_options)


def _create_generation_with_feedback_column(
    params: GenerationWithFeedbackConfig, **column_options: Any
) -> dd.CustomColumnConfig:
    generator = dd.custom_column_generator(
        required_columns=sorted(
            set(params.required_columns).union(
                *(judge.column.required_columns for judge in params.judges)
            )
            - {params.name}
        ),
        side_effect_columns=params.side_effect_columns,
        model_aliases=sorted(
            set(params.model_aliases)
            | {judge.column.model_alias for judge in params.judges}
        ),
    )(_run_column)

    return dd.CustomColumnConfig(
        name=params.name,
        generator_function=generator,
        generator_params=params,
        **column_options,
    )


async def _run_column(
    row: dict,
    generator_params: GenerationWithFeedbackConfig,
    models: dict[str, ModelFacade],
) -> dict:
    params = generator_params
    judges = [(judge, create_response_recipe(judge.column)) for judge in params.judges]
    judgments: dict[str, tuple[BaseModel, Trace]] = {}
    external_inputs = set(params.required_columns).union(
        *(judge.column.required_columns for judge in params.judges)
    ) - {params.name}
    # DD decodes declared storage fields. Recursing into the resulting objects
    # would also parse literal values such as an album named "1989".
    inputs = {key: row[key] for key in sorted(external_inputs)}

    conversations = defaultdict(Conversation) if params.with_conversations else {}
    generation_models = {alias: models[alias] for alias in params.model_aliases}

    def generate_candidate(
        feedback: str,
    ) -> Awaitable[tuple[BaseModel, Trace | dict[str, Trace]]]:
        options = {"conversations": conversations} if params.with_conversations else {}
        return params.generation_function(
            deepcopy({key: inputs[key] for key in params.required_columns}),
            dict(generation_models),
            feedback,
            **options,
        )

    async def judge_candidate(
        candidate: BaseModel, traces: Trace | dict[str, Trace]
    ) -> str:
        _validate_histories(params, traces)
        return await _judge_candidate(
            candidate,
            traces,
            row=inputs,
            name=params.name,
            models=models,
            judges=judges,
            judgments=judgments,
        )

    candidate, traces, attempts = await _run_feedback_loop(
        generate=generate_candidate,
        judge=judge_candidate,
        run_config=params.run_config,
        conversations=conversations,
    )
    _store_output(row, params, candidate, traces)
    for judge, _ in judges:
        response, trace = judgments[judge.column.name]
        _store_output(row, judge.column, response, trace)
    row[f"{params.name}__attempts"] = attempts
    return row


async def _judge_candidate[TraceT: Trace | dict[str, Trace]](
    candidate: BaseModel,
    _traces: TraceT,
    *,
    row: dict,
    name: str,
    models: dict[str, ModelFacade],
    judges: list[tuple[JudgeFeedback, ResponseRecipe]],
    judgments: dict[str, tuple[BaseModel, Trace]],
) -> str:
    """Judge a logical candidate record and retain the current judge results."""
    record = {**row, name: candidate.model_dump(mode="json")}
    judgments.clear()
    failures = {}
    for judge, recipe in judges:
        column = judge.column
        response, trace = await _generate_once(
            record, models, config=column, recipe=recipe
        )
        judgments[column.name] = response, trace
        scores = response.model_dump(mode="json")
        descriptions = {score.name: score.description for score in column.scores}
        rejected = {
            key: {
                **scores[key],
                "description": descriptions[key],
                "min_score": minimum,
            }
            for key, minimum in judge.min_scores.items()
            if scores[key]["score"] < minimum
        }
        rejected.update(
            {
                key: {
                    **scores[key],
                    "description": descriptions[key],
                    "allowed_values": values,
                }
                for key, values in judge.allowed_values.items()
                if scores[key]["score"] not in values
            }
        )
        if rejected:
            failures[column.name] = rejected
    if not failures:
        return ""
    return (
        "\n\nRevise the previous candidate to satisfy every failed judge criterion. "
        "Preserve the original requirements and the parts that already pass.\n"
        f"Previous candidate:\n{serialize_data(record[name])}\n"
        f"Failed judge criteria:\n{serialize_data(failures)}"
    )


async def generate_structured(
    *,
    row: dict,
    models: dict[str, ModelFacade],
    model_alias: str,
    prompt: str,
    generation_schema: type[GeneratedT],
    name: str = "candidate",
    feedback: str = "",
    conversation: Conversation | None = None,
    finalizer: Callable[[GeneratedT, dict], BaseModel | Awaitable[BaseModel]]
    | None = None,
    finalizer_required_columns: list[str] | None = None,
    judges: list[JudgeFeedback] | None = None,
    run_config: dd.RunConfig | None = None,
    **generation_options: Any,
) -> tuple[BaseModel, Trace]:
    """Generate, validate, optionally finalize, and judge a structured object.

    Omit ``run_config`` for one attempt, as used inside a custom callback's
    shared budget. With a run config, this primitive owns correction/restart
    recovery. ``judges`` use the same configurations and model map as columns.
    Judge prompts read the generated object under ``name``. ``row`` contains
    logical Python values and is not JSON-decoded. Finalizers receive fresh
    copies of only their declared row inputs. Generation and judges reject
    ``multi_modal_context`` before any model calls.

    A fresh call owns a private Conversation. New conversations must start empty.
    Pass an existing ``conversation`` to retain responses across calls. After an
    answer, provide feedback or change the rendered user request. Unchanged
    requests append only feedback. Changed requests append their new text without
    repeating schema instructions. One conversation uses one model, schema, and
    tool config. Unanswered MCP checkpoints can resume without a new user message.
    Failed parses remain in history. Confirmed token/context truncation raises
    immediately, preserving DD's diagnostic. Other expected validation failures
    follow the recovery settings. Provider and programming errors propagate.
    """
    if not isinstance(generation_schema, type) or not issubclass(
        generation_schema, BaseModel
    ):
        raise InvalidConfigError("generation_schema must be a subclass of BaseModel.")
    if conversation is not None and not isinstance(conversation, Conversation):
        raise InvalidConfigError("conversation must be a Conversation.")
    try:
        generation_config = dd.LLMStructuredColumnConfig(
            name=name,
            model_alias=model_alias,
            prompt=prompt,
            output_format=generation_schema,
            **generation_options,
        )
    except ValidationError as exc:
        raise InvalidConfigError(f"Invalid generation configuration: {exc}") from exc
    if (
        generation_config.skip is not None
        or generation_config.drop
        or generation_config.multi_modal_context
    ):
        raise InvalidConfigError(
            "Individual generation calls do not support skip, drop, or multi_modal_context."
        )
    if any(judge.column.multi_modal_context for judge in judges or ()):
        raise InvalidConfigError("Feedback judges do not support multi_modal_context.")
    judge_recipes = [
        (judge, create_response_recipe(judge.column)) for judge in judges or ()
    ]
    names = [name, *(judge.column.name for judge in judges or ())]
    if len(names) != len(set(names)):
        raise InvalidConfigError("Generation and judge names must differ.")
    missing_models = {
        model_alias,
        *(judge.column.model_alias for judge in judges or ()),
    } - models.keys()
    if missing_models:
        raise InvalidConfigError(
            f"Missing generation models: {sorted(missing_models)}."
        )
    conversation = conversation if conversation is not None else Conversation()

    generate_candidate = partial(
        _generate_once,
        row,
        models,
        config=generation_config,
        recipe=_LogicalPydanticRecipe(generation_schema),
        finalizer=finalizer,
        finalizer_required_columns=finalizer_required_columns,
        conversation=conversation,
    )
    judge_candidate: Callable[[BaseModel, Trace], Awaitable[str]] = partial(
        _judge_candidate,
        row=row,
        name=name,
        models=models,
        judges=judge_recipes,
        judgments={},
    )

    candidate, trace, _ = await _run_feedback_loop(
        generate=generate_candidate,
        judge=judge_candidate,
        run_config=run_config
        or dd.RunConfig(
            max_conversation_correction_steps=0, max_conversation_restarts=0
        ),
        conversations={"candidate": conversation},
        feedback=feedback,
    )
    return candidate, trace


async def _generate_once(
    row: dict,
    models: dict[str, ModelFacade],
    feedback: str = "",
    *,
    config: dd.LLMStructuredColumnConfig | dd.LLMJudgeColumnConfig,
    recipe: ResponseRecipe,
    finalizer: Callable[..., BaseModel | Awaitable[BaseModel]] | None = None,
    finalizer_required_columns: list[str] | None = None,
    conversation: Conversation | None = None,
) -> tuple[BaseModel, Trace]:
    """Render, complete, validate, and optionally finalize one response."""
    context = deepcopy({key: row[key] for key in finalizer_required_columns or ()})
    renderer = RecordBasedPromptRenderer(response_recipe=TextResponseRecipe())
    prompt = (
        renderer.render(
            record=row,
            prompt_template=config.prompt,
            prompt_type=PromptType.USER_PROMPT,
        )
        or ""
    )
    system_prompt = renderer.render(
        record=row,
        prompt_template=config.system_prompt,
        prompt_type=PromptType.SYSTEM_PROMPT,
    )
    value, trace = await _complete_and_parse(
        models[config.model_alias],
        conversation=conversation if conversation is not None else Conversation(),
        prompt=recipe.apply_recipe_to_user_prompt(prompt),
        request_prompt=prompt,
        system_prompt=recipe.apply_recipe_to_system_prompt(system_prompt),
        feedback=feedback,
        recipe=recipe,
        tool_alias=config.tool_alias,
    )
    if finalizer is not None:
        try:
            value = await asyncio.to_thread(finalizer, value, context)
            if isawaitable(value):
                value = await value
        except ValueError as error:
            raise _validation_failure(error) from error
        if not isinstance(value, BaseModel):
            raise TypeError("A finalizer must return a Pydantic model.")
    return value, trace


def _validate_histories(
    config: GenerationWithFeedbackConfig | dd.LLMJudgeColumnConfig,
    histories: Trace | dict[str, Trace],
) -> None:
    """Reject invalid enabled traces before calling judges or storing output."""
    if config.with_trace == dd.TraceType.NONE and not config.extract_reasoning_content:
        return
    if not isinstance(histories, (list, dict)):
        raise TypeError("Returned histories must be a list or a dictionary of lists.")
    if isinstance(config, GenerationWithFeedbackConfig):
        returned = set(histories) if isinstance(histories, dict) else None
        declared = set(config.trace_names) if config.trace_names is not None else None
        if returned != declared:
            raise TypeError("Returned histories must match trace_names.")
    traces = histories.values() if isinstance(histories, dict) else [histories]
    if any(
        not isinstance(trace, list)
        or any(not isinstance(message, ChatMessage) for message in trace)
        for trace in traces
    ):
        raise TypeError("Returned histories must contain lists of ChatMessage values.")


def _store_output(
    row: dict,
    config: GenerationWithFeedbackConfig | dd.LLMJudgeColumnConfig,
    response: BaseModel,
    histories: Trace | dict[str, Trace],
) -> None:
    """Store a validated output and its configured traces and reasoning."""
    _validate_histories(config, histories)
    row[config.name] = response.model_dump(mode="json")
    if config.with_trace == dd.TraceType.NONE and not config.extract_reasoning_content:
        return
    if isinstance(histories, list):
        _store_history(
            row,
            config.name,
            histories,
            config.with_trace,
            config.extract_reasoning_content,
        )
    else:
        for key, history in histories.items():
            _store_history(
                row,
                f"{config.name}__{key}",
                history,
                config.with_trace,
                config.extract_reasoning_content,
            )


def _store_history(
    row: dict,
    name: str,
    trace: Trace,
    with_trace: dd.TraceType,
    extract_reasoning_content: bool,
) -> None:
    last_assistant = next((m for m in reversed(trace) if m.role == "assistant"), None)
    if with_trace == dd.TraceType.ALL_MESSAGES:
        row[f"{name}__trace"] = [message.to_dict() for message in trace]
    elif with_trace == dd.TraceType.LAST_MESSAGE:
        row[f"{name}__trace"] = [last_assistant.to_dict()] if last_assistant else []
    if extract_reasoning_content:
        reasoning = last_assistant.reasoning_content if last_assistant else None
        row[f"{name}__reasoning_content"] = (
            reasoning.strip() or None if reasoning is not None else None
        )
