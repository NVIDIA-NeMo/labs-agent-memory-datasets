# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-generation prompt composition."""

from nemo_memory_datasets.prompts import format_prompt_section


def build_task_prompt(
    blueprint_json: str,
    scenario_description: str,
    mcp_tool_specs: str,
    task_generation_hint: str | None = None,
    private_context: str = "",
) -> str:
    sections = [
        format_prompt_section(
            "Background",
            """You are generating one sequential task sequence for a memory benchmark dataset. Each generated step corresponds to a real executable task. Steps may establish facts, recall earlier facts, do both, or perform self-contained work. Only designated reading tasks omit facts they require the agent to remember.

The task sequence contains executable tasks only; it does not include synthetic reference trajectories.""",
        ),
        format_prompt_section(
            "Task",
            """Generate the complete ordered task sequence as a steps collection. Produce exactly one GeneratedTaskStep for each step_brief in the blueprint, in the same order.""",
        ),
        format_prompt_section("Task sequence blueprint", blueprint_json),
        format_prompt_section("Scenario", scenario_description),
        format_prompt_section("Available MCP tools", mcp_tool_specs),
    ]
    if task_generation_hint:
        sections.append(
            format_prompt_section(
                "Domain task-generation guidance",
                task_generation_hint,
            )
        )
    if private_context:
        sections.append(
            format_prompt_section(
                "Private environment guidance",
                f"{private_context}\n\nUse private environment dynamics to design tasks where the agent learns through actions and environment feedback, then applies those lessons in later tasks. In user_turns, state the user's goal, public context, and new user-provided requirements. NEVER reveal private dynamics or give advice that discloses them.",
            )
        )
    sections.extend(
        (
            format_prompt_section(
                "User-message writing and formatting",
                """Use these Simplified Technical English principles for every user_turn:
- State the requested outcome first. Then give necessary context and constraints.
- Use short sentences with one main idea. Aim for 20 words or fewer for instructions and 25 for descriptions. Preserve meaning when splitting sentences.
- Use active voice, direct verbs and familiar words. Use the same term for the same concept. Make conditions and references explicit. Explain unfamiliar terms.
- Remove filler, idioms and unnecessary jargon. Keep necessary technical terms.
- Preserve exact names, identifiers, values, units, deadlines and quoted text when those details belong in the current request. Preserve scope, authority and uncertainty. Clearer writing must not reveal omitted memory dependency facts.
- Use short paragraphs. Insert blank lines between different topics or requests. Use optional Markdown lists for requirements or constraints, and numbered lists only when the user requires a sequence. Use inline code or emphasis when useful.
- Keep simple requests short. One user_turn may contain multiple paragraphs or Markdown; line breaks do not create additional messages.

Avoid: "Conduct an assessment of the project files and provide notification of missing documents while ensuring that the existing access permissions are retained."
Prefer:
Review the project files.

- Leave access permissions unchanged.
- Report any missing documents.

Before returning, silently review each message for clarity, readable formatting, and preservation of the task's meaning and memory boundaries.""",
            ),
            format_prompt_section(
                "Keep dependency facts out of user turns",
                """For each step, look up every read_dependency_id in the blueprint's dependencies. Those facts may appear in the later environment and verifier, but they are forbidden in that step's user_turns.

Do not copy those facts or their specific values into the user's request. This includes hostnames, IP addresses, ports, timeout values, file paths, root-cause phrases, service names that reveal the answer, and previous answer text. The user request must refer indirectly to prior work instead.

For recalled facts, describe the user's symptom, goal, or follow-up request without diagnostic statements or fix instructions that disclose those facts. A step that also establishes new facts may state its new choices explicitly; the prohibition applies to its read dependencies, not its write dependencies.""",
            ),
            format_prompt_section(
                "Instructions",
                """- Generate exactly one step for each step_brief, in blueprint order.
- Give every step a short descriptive name that summarizes its user-visible task.
- Preserve every user-visible outcome, detail, constraint, and authorization in the corresponding step_brief. Do not weaken or omit required work; compatible supporting work is allowed when it remains within scope and authorization.
- Every step must be executable on its own by Harbor.
- Ask only for actions supported by the available MCP tools. When the blueprint requires one specific action or target, make it identifiable through user-turn context or an intended memory dependency. When a range of actions is acceptable, state the objective, constraints, and authority clearly enough that the agent can choose any valid option and the verifier can accept legitimate alternatives.
- user_turns must contain exactly one message asking only for that step's work. It may mention the larger goal as context, but must not ask the agent to perform future step briefs or complete the whole sequence early.
- Treat each user_turn as the first message in a fresh agent session. It must use natural user language with a concrete request or action, not dialogue, benchmark narration, or a continuation of another generated turn.
- Do not make a user_turn a conversational handoff or transcript reference such as "Great", "Perfect", "now go ahead", "as discussed", "earlier", "the shortlist we picked", or "we identified". A later task may rely on hidden memory, but its fresh request should state the current goal plainly and let memory supply details that are not restated.
- Keep each user turn consistent with the requested scope and authorization. A request to inspect, make a plan, or wait for approval must not claim that a change was approved or performed.
- Do not restate read-dependency facts in user_turns. For reading tasks, the user may refer naturally to "the same service", "the endpoint from last time", or "the prior fix", but must omit exact dependency facts such as hostnames, ports, timeout values, file paths, root-cause details, and previous answer text.
- Reading tasks should be difficult or fail-prone without the dependency facts named in read_dependency_ids.
- Follow each brief's write_dependency_ids and read_dependency_ids. Establish new facts in their designated steps, including steps that also recall earlier facts. A user-supplied new fact must appear in its introducing request. Tasks with no read dependencies must have sufficient current instructions and tool state to act without prior memory. Do not add unstated memory requirements to those tasks.""",
            ),
        )
    )
    return "\n\n".join(sections) + "\n"
