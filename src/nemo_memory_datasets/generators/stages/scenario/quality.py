# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic quality gates for generated scenarios."""

from nemo_memory_datasets.generators.quality import (
    BinaryJudgeCriterion,
    BinaryJudgeRubric,
)

SCENARIO_SEMANTIC_QUALITY_COLUMN = "scenario_semantic_quality"
SCENARIO_SEMANTIC_QUALITY_RUBRIC = BinaryJudgeRubric(
    name=SCENARIO_SEMANTIC_QUALITY_COLUMN,
    criteria=(
        BinaryJudgeCriterion(
            name="broad_user_goal",
            description=(
                "Whether the scenario describes the user's goal at the scenario "
                "level of abstraction."
            ),
            fail_description=(
                "The broad user goal is absent, unclear, or replaced by concrete "
                "task execution details."
            ),
            pass_description=(
                "The output clearly describes a broad user goal without turning it "
                "into an executable task specification."
            ),
        ),
        BinaryJudgeCriterion(
            name="conceptual_session_evolution",
            description=(
                "Whether the scenario explains conceptually how the goal evolves "
                "across sessions."
            ),
            fail_description=(
                "The evolution is absent, specifies an exact number or numbered "
                "sequence of sessions, or provides per-session action plans."
            ),
            pass_description=(
                "The output describes cross-session evolution conceptually without "
                "fixing the session count, sequence, or actions."
            ),
        ),
        BinaryJudgeCriterion(
            name="conceptual_memory_dependency",
            description=(
                "Whether the intended dependency on memory is described at a "
                "conceptual level."
            ),
            fail_description=(
                "The memory dependency is absent or is expressed as milestones, "
                "carried bindings, dependency records, or other blueprint-level "
                "structures."
            ),
            pass_description=(
                "The output explains conceptually what prior information, decision, "
                "or derived insight later work must remember or use."
            ),
        ),
        BinaryJudgeCriterion(
            name="dependency_source_alignment",
            description=(
                "Whether the scenario's primary memory dependency genuinely uses "
                "the sampled memory dependency source."
            ),
            fail_description=(
                "The sampled source is merely named, or the later-needed information "
                "actually comes from a different and easier source."
            ),
            pass_description=(
                "The scenario conceptually explains how its primary later-needed "
                "information genuinely originates from the sampled source."
            ),
        ),
        BinaryJudgeCriterion(
            name="non_prescriptive_realization",
            description=(
                "Whether broad operations remain non-prescriptive and leave their "
                "concrete realization to later pipeline stages."
            ),
            fail_description=(
                "The output contains verbatim user utterances; invents specific "
                "events, people, documents, or other eventual task entities; gives "
                "resource IDs or concrete state inventories; specifies exact items "
                "to create, add, remove, save, reorder, or otherwise mutate; gives "
                "expected tool calls, arguments, or call sequences; or prescribes "
                "expected agent responses."
            ),
            pass_description=(
                "Broad operations are described without concrete entities, state, "
                "mutations, tool usage, utterances, or agent responses."
            ),
        ),
    ),
)

SCENARIO_LEVEL_ABSTRACTION_GUIDANCE = """\
Evaluate whether the generated scenario stays at scenario-level abstraction.
The scenario may name broad kinds of operations supported by the registered
tools, but it must leave concrete task construction, execution planning, state
materialization, user-message authoring, and expected outcomes to later stages.
Judge dependency-source alignment conceptually; do not require concrete entities
or task steps to establish that the sampled source is genuine.
"""
