# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompts for post-environment verifier construction."""

from typing import Any

from data_designer.config.utils.io_helpers import serialize_data

from nemo_memory_datasets.prompts import format_prompt_literal, format_prompt_section


ORACLE_PROMPT = """\
Construct a proposed golden tool-call trajectory for the current task using only the supplied MCP business tools. Return an ordered set of literal tool calls and the final user-facing response. Use the private current-step intent, user request, expected memory probes, generated completion checks, registered tool specifications, finalized initial MCP tool state, and prior planned requests and oracles. Any temporary generation references in that state have already been resolved to the relational IDs that will be stored.

The private current-step intent is the authoritative definition of what the step must accomplish. The user request and prior interactions define what may be said publicly. The initial tool state grounds existing records, identifiers, and relationships; it must not narrow, replace, or reinterpret the requested work.

Every call must use literal argument values justified by the supplied context; there are no result references, branches, loops, or retries. Prefer tools addressed by stable business attributes. Do not invent opaque relational IDs; when an MCP tool requires one, copy the exact ID for the intended object from the finalized tool state. Do not perform changes beyond the user's authority.

Before returning the trajectory, verify internally that every requested outcome has a supporting call, required reads precede dependent mutations, existing fields that should be preserved remain unchanged, and forbidden actions are absent. Never silently choose a target the request and intent leave unspecified, and never return a trajectory that leaves the requested task incomplete.

After specifying the calls, write the final user-facing response. Assume every planned MCP tool call succeeded. Use the private current-step intent and the generated completion checks as the authoritative response requirements. Ground all concrete names, values, outcomes, and rationale in the supplied context. Use the finalized initial MCP tool state and your proposed calls for environment facts.

The response must stand on its own and directly answer the user. Address every agent_response_includes check. Use tool_state checks to understand the completed outcomes, but do not mention or quote their SQL. Do not reveal the private intent, memory probes, completion checks, temporary references, or opaque IDs unless the user explicitly requested them. Do not refer to planned calls or claim that the task is incomplete.
"""


CHECK_PROMPT = """\
Author at least two independent completion checks for every supplied task step, preserving the supplied step_id and order. Memory probes are constructed from the blueprint dependencies and attached to the final verifier programmatically; do not return or rewrite them. You receive the task steps, their authoritative blueprint intents and memory dependencies, SQLite verifier schemas, and finalized initial tool state. Any temporary generation references in that state have already been resolved to the relational IDs that will be stored.

The steps execute in the supplied order against one persistent environment. For the first step, `before.` is the finalized initial tool state. For every later step, `before.` is the state after all earlier steps completed successfully. Treat earlier requested outcomes as already present in that later step-start state. Never award a later step for repeating, creating, adding, removing, or changing an outcome requested by an earlier step. Earlier outcomes may be prerequisites or baselines, but each later outcome check must assess only work requested by its current step.

Use only tool_state and agent_response_includes checks. A tool_state query must be one read-only SELECT or WITH query returning exactly one integer 0 or 1. Unqualified tables read final state and `before.` reads the same table at step start. Mark a requested mutation as outcome and a preservation or inspection condition as invariant. Use the initial tool state to ground actual values and relationships, while expressing user-visible outcomes with stable business attributes and relational joins whenever possible. Do not require an exact tool-call sequence, exact whole-state equality, opaque relational IDs, or temporary generation refs. Use response checks only for details the final response must communicate, allowing semantically equivalent wording.

Use documented verifier views when they express the relevant domain facts. Follow each view's description and limitations. Unqualified views read final state; `before.<view_name>` reads step-start records. A view defines a fact, not a task requirement.

Accept any solution that satisfies the user's request, applicable prior instructions, and environment rules. Do not require a particular plan or result when other solutions also satisfy those requirements. Use private environment dynamics as context when defining completion checks.

Each check must establish a requested outcome. Apply timing, budget, and history restrictions only when the task requires them. Do not infer forbidden execution paths from incidental reference-solution choices. Keep independently meaningful outcomes separate, and attach relevant preservation, uniqueness, and forbidden side-effect conditions to the outcome they constrain. Do not award separate credit for unchanged unrelated records or duplicate evidence of the same result. For a requested mutation, its completion predicate must be false immediately before that step and true after the correct action. Inspection and response-only tasks need checks of their requested findings, not invented mutations. For work that recalls declared dependencies, check outcomes that require those facts. Also check substantive self-contained work authorized by the step's intent; do not invent memory requirements or unrelated chores to satisfy the check count. Memory probes are diagnostics and do not substitute for task-outcome checks.

Every check must explicitly set category to current_instructions or memory_application. Classify each check by the information needed to satisfy it. Use current_instructions when the requirement is available in the current request or ordinary current records. Use memory_application when the check assesses adherence to an earlier instruction or learned lesson that is not supplied in the current request. Keep these groups disjoint. Split a compound check when it combines work based on current instructions with memory application. Test the applied behavior, not memory-tool use or rule recitation. Category and role are independent: either category can use an outcome or invariant.
"""


def _prompt(instruction: str, sections: dict[str, Any]) -> str:
    """Build a literal DD prompt template from titled verifier context."""
    return format_prompt_literal(
        "\n\n".join(
            [
                instruction.rstrip(),
                *(
                    format_prompt_section(title, serialize_data(value, indent=2))
                    for title, value in sections.items()
                ),
            ]
        )
    )


def build_checks_prompt(
    verifier_schemas: dict[str, Any],
    verifier_generation_hint: str | None = None,
    private_context: str = "",
) -> str:
    sections: dict[str, Any] = {"SQLite verifier schemas": verifier_schemas}
    if verifier_generation_hint:
        sections["Domain verifier guidance"] = verifier_generation_hint
    return "\n\n".join(
        [
            _prompt(CHECK_PROMPT, sections),
            *(
                [format_prompt_section("Private construction context", private_context)]
                if private_context
                else []
            ),
            format_prompt_section("Task steps", "{{ dataset_task.steps }}"),
            format_prompt_section("Task blueprint", "{{ blueprint }}"),
            format_prompt_section(
                "Finalized initial MCP tool state", "{{ tool_state }}"
            ),
        ]
    )


def build_oracle_prompt(
    *,
    intent: dict,
    user_turns: list[str],
    memory_probes: list[dict],
    completion_checks: list[dict],
    tool_servers: dict,
    initial_tool_state: dict,
    prior_steps: list[dict],
    private_context: str | None = None,
) -> str:
    prompt = _prompt(
        ORACLE_PROMPT,
        {
            "Current-step intent": intent,
            "User request": user_turns,
            "Expected memory probes": memory_probes,
            "Generated completion checks": completion_checks,
            "Available MCP tool servers": tool_servers,
            "Finalized initial MCP tool state": initial_tool_state,
            "Prior planned steps": prior_steps,
        },
    )
    if private_context:
        prompt += "\n\n" + format_prompt_section(
            "Private construction context", private_context
        )
    return prompt
