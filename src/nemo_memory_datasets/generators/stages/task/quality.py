# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic quality gate for materialized task instructions."""

from nemo_memory_datasets.generators.quality import (
    BinaryJudgeCriterion,
    BinaryJudgeRubric,
)

TASK_SEMANTIC_QUALITY_COLUMN = "task_semantic_quality"
TASK_SEMANTIC_QUALITY_RUBRIC = BinaryJudgeRubric(
    name=TASK_SEMANTIC_QUALITY_COLUMN,
    criteria=(
        BinaryJudgeCriterion(
            name="blueprint_alignment",
            description="Whether every task step faithfully implements its blueprint brief.",
            fail_description=(
                "A step omits, contradicts, or weakens required work, or adds work "
                "that conflicts with the blueprint, exceeds scope or authority, "
                "creates unrequested effects, or consumes a later step."
            ),
            pass_description=(
                "Each task step preserves all user-visible outcomes, details, and "
                "constraints in its corresponding blueprint brief; any supporting "
                "work remains compatible with scope, authority, and progression."
            ),
        ),
        BinaryJudgeCriterion(
            name="dependency_non_leakage",
            description=(
                "Whether later user requests preserve the intended memory dependency."
            ),
            fail_description=(
                "A later request reveals or restates a fact that its blueprint brief "
                "requires the agent to recall from an earlier step."
            ),
            pass_description=(
                "Requests omit the answer-bearing facts listed in their brief's "
                "read_dependency_ids. Steps without reads may state their current "
                "choices, and steps with writes may introduce those new facts."
            ),
        ),
        BinaryJudgeCriterion(
            name="executable_specificity",
            description=(
                "Whether each generated user turn defines executable work and the "
                "bounds of any legitimate agent choice."
            ),
            fail_description=(
                "The work is unsupported by registered tools, omits a particular "
                "action or target required by the blueprint, or leaves the acceptable "
                "outcome set too vague to evaluate."
            ),
            pass_description=(
                "The work is supported by registered tools and either identifies a "
                "required action or target, or defines objectives and constraints "
                "under which multiple agent-selected outcomes are valid."
            ),
        ),
        BinaryJudgeCriterion(
            name="scope_and_authorization",
            description=(
                "Whether the generated user turns preserve the blueprint's scope and "
                "user authority."
            ),
            fail_description=(
                "A request expands the scope, removes a constraint, authorizes a "
                "forbidden action, or asks for work outside the user's authority."
            ),
            pass_description=(
                "Every request preserves the blueprint's scope, constraints, and "
                "authorization boundaries."
            ),
        ),
        BinaryJudgeCriterion(
            name="step_progression",
            description=(
                "Whether task requests preserve the blueprint's ordered progression."
            ),
            fail_description=(
                "An earlier request performs future-step work, or steps repeat, "
                "collapse, or reorder the intended workflow."
            ),
            pass_description=(
                "Each request performs only its current brief and leaves future-step "
                "work for the correct later request."
            ),
        ),
        BinaryJudgeCriterion(
            name="private_environment_non_leakage",
            description="Whether user turns omit hidden facts from private environment guidance. Score 1 if that section is absent.",
            fail_description="The private environment guidance is present, and a user turn reveals its hidden facts, rules, or exceptions through statements, hints, or advice.",
            pass_description="User requests omit private environment guidance. The task provides no hints or constraints that reveal hidden knowledge about the environment.",
        ),
    ),
)

TASK_SEMANTIC_QUALITY_GUIDANCE = """\
Compare task step N only with blueprint step brief N. The blueprint is private
authoritative intent; the generated task contains the user-facing instructions.
Judge conformance on user-visible work. Do not require generated user turns to
mention hidden benchmark mechanics such as check construction, environment
construction or internal identifiers.
For dependency_non_leakage, evaluate only the brief's read dependencies. A step may
introduce new facts while recalling others, or perform self-contained work with
no reads. Do not require a reading request to repeat a read dependency. Confirm it
contains enough public context to apply the remembered fact without revealing
the fact itself. Distinguish accidental underspecification from intentional agent
latitude: multiple actions or targets may be valid when the blueprint and user
turn define an evaluable objective, constraints, and authority without requiring
one hidden choice. Reject ambiguity only when the blueprint requires a particular
choice or the acceptable outcome set cannot be determined.
"""
