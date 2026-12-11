# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-blueprint prompts."""

from nemo_memory_datasets.prompts import (
    format_memory_dependency_source_description_lookup,
    format_prompt_section,
    format_stressor_description_lookup,
)

TASK_BLUEPRINT_PROMPT = "\n\n".join(
    (
        format_prompt_section(
            "Background",
            """We are generating rows for a memory benchmark dataset. Each row is a sequential
task sequence: an ordered chain of executable tasks. Facts may be established
throughout the sequence and recalled by later tasks without being restated in
their user prompts. Some tasks are self-contained and require no prior memory.
Avoid establishing all facts in the first step - interleave fact establishment
and recall throughout the sequence.

The generated dataset contains executable tasks and no synthetic reference
trajectories.""",
        ),
        format_prompt_section(
            "Task",
            """Generate a TaskBlueprint. Only plan the task sequence and dependency
graph. Do not generate full steps, checks, or memory probes in this blueprint.

The task sequence has {{ n_task_steps }} task steps.""",
        ),
        format_prompt_section(
            "Memory dependency source: {{ memory_dependency_source }}",
            f"""Use **{{{{ memory_dependency_source }}}}** as the source of at least one
central dependency that later steps materially use:

{format_memory_dependency_source_description_lookup()}

Other dependencies may use another qualified source, but do not substitute an
easier source for this required one.""",
        ),
        format_prompt_section(
            "Required dependency structure",
            """- The sequence must contain at least one meaningful cross-step memory dependency.
- A step may establish facts, recall earlier facts, do both, or do neither.
  Task 1 cannot read prior dependencies, but it need not establish any.
- For sequences longer than two steps, distribute first introductions across
  multiple steps. Keep Step 1 focused on its immediate work rather than an
  inventory of future decisions. Vary the delays and order of recall; facts need
  not be recalled in their order of introduction.
- written_in_step_index must identify the first step where the agent actually
  learns the fact. Introducing a fact in Step 1 and referring to it again later
  does not count as later fact establishment.
- Every declared dependency must have at least one reader strictly after its writer.
  Never require a fact before it is established or in the session establishing it.
- Every step brief must include both write_dependency_ids and read_dependency_ids;
  use [] when that step has no dependencies in that direction.
- A dependency must be a durable fact that materially benefits from memory and
  follows the sampled dependency-source requirement above.
- Do not use current resource contents, membership, status, configuration, or other
  state that a later agent can recover with a straightforward list, get, or search
  operation. An earlier task observing or changing a fact does not make that fact a
  meaningful memory dependency when the current environment remains authoritative.
- Check recoverability at each reading step, including state and audit records
  produced by earlier actions. If an earlier action exposes the complete answer,
  that answer cannot remain the sole memory dependency for later work. Preserve
  legitimate state and history rather than hiding them to force a memory test.
- State each dependency's scope and the fact, choice, or rule the later task needs.
  Resolve required values here rather than leaving placeholders for task generation.
  A user decision must be explicitly supplied in its introducing user turn;
  other dependency sources must be supported by the planned observations.
- Treat each dependency fact as the canonical memory-probe description. Write one
  standalone, atomic takeaway rather than a summary, inventory, or instruction to
  remember something.
- Ground the fact in information the agent can observe through authorized user turns,
  tool results, or earlier memory. Do not claim an approval, mutation, or completed
  outcome unless the planned interaction authorizes or reveals it.
- Prefer durable rules, relationships, constraints, and conclusions over volatile
  values. Use an exact identifier or complete list only when later work cannot act
  correctly without that exact information.
- Plan enough substantive work to support at least two outcome checks per step.
  Preservation conditions and duplicate checks of one outcome are not additional work.
- Each dependency must capture one semantically distinct reusable fact. Do not create
  separate dependencies for aliases of the same resource (for example, its name and
  ID) or for item lists that only support the same rule.
- Prefer a resource's role, user-visible name, or decision rule over exact identifiers
  or item lists. Use exact identifiers or item lists only when a later task has no
  other way to act correctly.
- Treat the user turn for each step as the first message in a fresh agent
  session, not as a continuation of a generated chat transcript.
- Requests that read dependencies must not restate their answer-bearing facts.
  Self-contained tasks must provide enough current information to act without memory.
- Later step briefs may name which dependency IDs are needed, but must not put
  the exact dependency fact into the later user's request.""",
        ),
        format_prompt_section(
            "Stressor for this task sequence: {{ stressor_template }}",
            f"""Use **{{{{ stressor_template }}}}** as the stressor for this sequence:

{format_stressor_description_lookup()}

Weave its dynamics into the execution chain.""",
        ),
    )
)

TASK_BLUEPRINT_QUALITY_GUIDANCE = """This blueprint is intended to become an executable
workload for testing an agent's memory across an ordered task sequence. It has already
passed deterministic dependency-graph validation. Do not reward it merely for saying
that it uses a stressor. Judge the explicit dependency facts and step briefs. Use the
MCP tool definitions to distinguish prior experience from current authoritative state;
judge what a later agent can recover through those tools, regardless of where the fact
first appeared. Evaluate memory quality on declared dependencies and designated
reading steps. Do not reject independent or establishment-only steps for lacking
recall, or invent dependencies for them. Judge progression and executability on
every step; require meaningful memory and stressor integration across the sequence."""
