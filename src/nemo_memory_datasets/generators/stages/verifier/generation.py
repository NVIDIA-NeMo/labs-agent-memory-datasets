# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the post-environment verifier stage."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import data_designer.config as dd
from jsonschema import FormatChecker
from jsonschema.validators import validator_for
from pydantic import RootModel

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import (
    BLUEPRINT_COLUMN,
    DATASET_TASK_COLUMN,
    TOOL_STATE_COLUMN,
    VERIFIER_COLUMN,
)
from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.generators import (
    CustomColumnWithFeedback,
    generate_structured,
    LLMStructuredColumnWithFeedback,
)
from nemo_memory_datasets.generators.stages.base import Stage
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.generators.stages.task.schemas import DatasetTask
from nemo_memory_datasets.generators.stages.verifier.checks import ToolStateCheck
from nemo_memory_datasets.generators.stages.verifier.generated import (
    GeneratedOracle,
    GeneratedVerifier,
    ProposedToolCall,
)
from nemo_memory_datasets.generators.stages.verifier.probes import MemoryProbe
from nemo_memory_datasets.generators.stages.verifier.prompts import (
    build_checks_prompt,
    build_oracle_prompt,
)
from nemo_memory_datasets.generators.stages.verifier.schemas import (
    Oracle,
    ToolCall,
    Verifier,
    VerifierStep,
)
from nemo_memory_datasets.prompts import (
    format_mcp_tool_servers,
    private_guidance_prompt,
    template_inputs,
)
from nemo_memory_datasets.tool_servers.sql import evaluate_query

VERIFIER_STAGE_NAME = "verifier"
CHECKS_COLUMN = "verifier_checks"
ORACLES_COLUMN = "verifier_oracles"


def _intents(blueprint: TaskBlueprint) -> list[dict]:
    """Pair each step brief with its expected memory dependencies."""
    dependencies = {
        dependency.dependency_id: dependency for dependency in blueprint.dependencies
    }
    intents = []
    for brief in blueprint.step_briefs:
        step_dependencies = []
        for expected_in, dependency_ids in (
            ("write", brief.write_dependency_ids),
            ("read", brief.read_dependency_ids),
        ):
            step_dependencies.extend(
                {
                    "dependency_id": dependency_id,
                    "expected_in": expected_in,
                    "fact": dependencies[dependency_id].fact,
                }
                for dependency_id in dependency_ids
            )
        intents.append(
            {
                "summary": brief.summary,
                "details": brief.key_details,
                "dependencies": step_dependencies,
            }
        )
    return intents


def _probes(intent: dict) -> list[MemoryProbe]:
    """Construct probes directly from authoritative blueprint dependencies."""
    return [
        MemoryProbe(
            probe_id=dependency["dependency_id"],
            expected_in=dependency["expected_in"],
            description=dependency["fact"],
        )
        for dependency in intent["dependencies"]
    ]


def _validate_tool_arguments(call: ProposedToolCall, schema: dict[str, Any]) -> None:
    """Validate one proposed call against its MCP input schema."""
    validator = validator_for(schema)(schema, format_checker=FormatChecker())
    errors = sorted(
        validator.iter_errors(call.arguments),
        key=lambda error: [str(part) for part in error.absolute_path],
    )
    if not errors:
        return

    details = []
    for error in errors:
        path = ".".join(str(part) for part in error.absolute_path)
        location = f"arguments.{path}" if path else "arguments"
        details.append(f"{location}: {error.message}")
    raise ValueError(
        f"invalid oracle arguments for {call.server}.{call.tool}:\n"
        + "\n".join(f"- {detail}" for detail in details)
    )


def _finalize_oracle(
    generated: GeneratedOracle,
    tools: dict[str, dict[str, dict[str, Any]]],
) -> Oracle:
    for call in generated.calls:
        if call.server not in tools:
            raise ValueError(f"unknown oracle MCP server: {call.server}")
        if call.tool not in tools[call.server]:
            raise ValueError(f"unknown oracle MCP tool for {call.server}: {call.tool}")
        _validate_tool_arguments(
            call,
            tools[call.server][call.tool]["inputSchema"],
        )
    return Oracle(
        calls=[
            ToolCall.model_validate(
                {
                    "server": call.server,
                    "tool": call.tool,
                    "arguments": call.arguments,
                }
            )
            for call in generated.calls
        ],
        response=generated.response,
    )


def _finalize_checks(
    generated: GeneratedVerifier, row: dict, *, domain: DomainDefinition
) -> GeneratedVerifier:
    """Validate task-step alignment and SQL checks against the initial state."""
    task = DatasetTask.model_validate(row[DATASET_TASK_COLUMN])
    if [step.step_id for step in generated.steps] != [
        step.step_id for step in task.steps
    ]:
        raise ValueError("generated verifier step IDs must match task order")
    initial_tool_state = row[TOOL_STATE_COLUMN]
    servers = {definition.name: definition for definition in domain.mcp_servers}
    with TemporaryDirectory(prefix="nemo-memory-verifier-") as directory:
        root = Path(directory)
        databases: dict[str, Path] = {}
        for step_index, step in enumerate(generated.steps):
            for check in step.checks:
                if not isinstance(check, ToolStateCheck):
                    continue
                definition = servers.get(check.server)
                if definition is None:
                    raise ValueError(
                        f"tool_state check {check.check_id!r} references unknown "
                        f"MCP server {check.server!r}"
                    )
                if check.server not in initial_tool_state:
                    raise ValueError(
                        f"finalized tool state is missing MCP server {check.server!r}"
                    )
                if check.server not in databases:
                    state_path = root / f"{check.server}.sqlite"
                    seed = initial_tool_state[check.server]
                    definition.server.store_type.materialize(state_path, seed)
                    databases[check.server] = state_path
                state_path = databases[check.server]
                result = evaluate_query(
                    state_path,
                    check.query,
                    before=state_path,
                )
                # Later steps begin after prior mutations, which are not replayed here.
                if step_index == 0 and check.role == "outcome" and result:
                    raise ValueError(
                        f"outcome check {check.check_id!r} already passes on initial state"
                    )
    return generated


async def _generate_oracles(
    row, models, feedback, *, conversations, config: GenerationConfig
):
    task = DatasetTask.model_validate(row[DATASET_TASK_COLUMN])
    blueprint = TaskBlueprint.model_validate(row[BLUEPRINT_COLUMN])
    checks = GeneratedVerifier.model_validate(row[CHECKS_COLUMN])
    tools = format_mcp_tool_servers(config.domain.mcp_servers)
    tool_specs = {
        server: {str(tool["name"]): tool for tool in specs}
        for server, specs in tools.items()
    }
    oracles: list[Oracle] = []
    for step, intent, generated_step in zip(
        task.steps, _intents(blueprint), checks.steps, strict=True
    ):
        oracle, _ = await generate_structured(
            name="oracle",
            models=models,
            model_alias=config.model.alias,
            conversation=conversations[step.step_id],
            prompt=build_oracle_prompt(
                intent=intent,
                user_turns=step.workload.user_turns,
                memory_probes=[
                    probe.model_dump(mode="json") for probe in _probes(intent)
                ],
                completion_checks=[
                    check.model_dump(mode="json") for check in generated_step.checks
                ],
                tool_servers=tools,
                initial_tool_state=row[TOOL_STATE_COLUMN],
                prior_steps=[
                    {
                        "request": previous_step.workload.user_turns,
                        **previous_oracle.model_dump(mode="json"),
                    }
                    for previous_step, previous_oracle in zip(task.steps, oracles)
                ],
                private_context=private_guidance_prompt(
                    config.domain.environment_rules,
                    config.domain.environment_dynamics_hint,
                ),
            ),
            generation_schema=GeneratedOracle,
            finalizer=lambda value, _context: _finalize_oracle(value, tool_specs),
            row=row,
            feedback=feedback,
        )
        oracles.append(cast(Oracle, oracle))
    return RootModel[list[Oracle]](oracles), {}


@dd.custom_column_generator(
    required_columns=[
        BLUEPRINT_COLUMN,
        DATASET_TASK_COLUMN,
        CHECKS_COLUMN,
        ORACLES_COLUMN,
    ],
)
def _assemble_verifier(row: dict, generator_params: None) -> dict:
    task = DatasetTask.model_validate(row[DATASET_TASK_COLUMN])
    blueprint = TaskBlueprint.model_validate(row[BLUEPRINT_COLUMN])
    checks = GeneratedVerifier.model_validate(row[CHECKS_COLUMN])
    oracles = RootModel[list[Oracle]].model_validate(row[ORACLES_COLUMN]).root
    row[VERIFIER_COLUMN] = Verifier(
        steps=[
            VerifierStep(
                step_id=step.step_id,
                memory_probes=_probes(intent),
                oracle=oracle,
                checks=generated_step.checks,
            )
            for step, intent, generated_step, oracle in zip(
                task.steps, _intents(blueprint), checks.steps, oracles, strict=True
            )
        ]
    ).model_dump(mode="json")
    return row


def build_verifier_stage(config: GenerationConfig) -> Stage:
    """Generate checks, generate complete oracles, then assemble the verifier."""
    domain, model = config.domain, config.model
    if not domain.mcp_servers:
        raise ValueError("verifier stage requires at least one MCP server")
    builder = dd.DataDesignerConfigBuilder(model_configs=[model])
    builder.add_column(
        LLMStructuredColumnWithFeedback(
            name=CHECKS_COLUMN,
            storage_encoding="json",
            model_alias=model.alias,
            generation_schema=GeneratedVerifier,
            prompt=build_checks_prompt(
                verifier_schemas={
                    definition.name: definition.verifier_schema
                    for definition in domain.mcp_servers
                },
                verifier_generation_hint=domain.verifier_generation_hint,
                private_context=private_guidance_prompt(
                    domain.environment_rules, domain.environment_dynamics_hint
                ),
            ),
            finalizer=partial(_finalize_checks, domain=domain),
            finalizer_required_columns=[DATASET_TASK_COLUMN, TOOL_STATE_COLUMN],
            run_config=config.run_config,
        )
    )

    builder.add_column(
        CustomColumnWithFeedback(
            name=ORACLES_COLUMN,
            storage_encoding="json",
            generation_function=partial(_generate_oracles, config=config),
            with_conversations=True,
            required_columns=[
                BLUEPRINT_COLUMN,
                DATASET_TASK_COLUMN,
                TOOL_STATE_COLUMN,
                CHECKS_COLUMN,
                *template_inputs(
                    domain.environment_rules, domain.environment_dynamics_hint
                ),
            ],
            model_aliases=[model.alias],
            run_config=config.run_config,
        )
    )

    builder.add_column(
        dd.CustomColumnConfig(
            name=VERIFIER_COLUMN,
            generator_function=_assemble_verifier,
            storage_encoding="json",
        )
    )
    return Stage(name=VERIFIER_STAGE_NAME, builder=builder)
