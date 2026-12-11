# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quality gates for task blueprints."""

from nemo_memory_datasets.generators.quality import (
    BinaryJudgeCriterion,
    BinaryJudgeRubric,
)

TASK_BLUEPRINT_VALIDATION_COLUMN = "task_blueprint_validation"
TASK_BLUEPRINT_SEMANTIC_QUALITY_COLUMN = "task_blueprint_semantic_quality"
TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC = BinaryJudgeRubric(
    name=TASK_BLUEPRINT_SEMANTIC_QUALITY_COLUMN,
    criteria=(
        BinaryJudgeCriterion(
            name="cross_step_memory",
            description=(
                "Whether the sequence includes genuine recall of durable facts "
                "established in earlier steps."
            ),
            fail_description=(
                "No later step genuinely needs earlier facts, or a designated "
                "reading step restates the answer-bearing facts it should recall."
            ),
            pass_description=(
                "At least one later step materially requires specific durable facts "
                "from earlier steps that its request does not restate. Other steps "
                "may establish facts or do self-contained work without recall."
            ),
        ),
        BinaryJudgeCriterion(
            name="dependency_source_alignment",
            description=(
                "Whether a central dependency genuinely uses the sampled memory "
                "dependency source."
            ),
            fail_description=(
                "The sampled source is merely named, or all central dependencies "
                "actually come from a different and easier source."
            ),
            pass_description=(
                "At least one central dependency that later steps materially use "
                "genuinely originates from the sampled source."
            ),
        ),
        BinaryJudgeCriterion(
            name="fact_specificity",
            description=(
                "Whether dependency facts are canonical probe-ready facts: "
                "standalone, atomic, observable, authorized, durable, and "
                "behaviorally testable."
            ),
            fail_description=(
                "A required fact is vague, subjective, unstable, unobservable, "
                "unauthorized, a summary or inventory, interchangeable, or omits "
                "the specific decision, rule, or conclusion that later work must "
                "apply."
            ),
            pass_description=(
                "Each required fact is one standalone, atomic takeaway grounded in "
                "authorized user turns, tool results, or earlier memory; tells a "
                "later agent exactly what to apply; and supports a concrete outcome "
                "check, even when the fact itself is available only in earlier "
                "interaction rather than tool state."
            ),
        ),
        BinaryJudgeCriterion(
            name="nontrivial_recovery",
            description=(
                "Whether each dependency is either unavailable from current "
                "authoritative state or recoverable only through substantial "
                "multi-step investigation or interaction."
            ),
            fail_description=(
                "At least one required dependency can be recovered through a "
                "straightforward list, get, search, or similar lookup against "
                "current authoritative state."
            ),
            pass_description=(
                "Each required dependency is either unavailable from current "
                "authoritative state or recoverable only through substantial "
                "multi-step investigation or interaction; none is available through "
                "a straightforward lookup."
            ),
        ),
        BinaryJudgeCriterion(
            name="step_progression",
            description="Whether the steps form a non-redundant workflow.",
            fail_description=(
                "Steps repeat work, or an earlier step effectively completes a later "
                "task."
            ),
            pass_description=(
                "Each step has distinct substantive work. Steps may be independent, "
                "establish facts, recall facts, or do both; no step completes "
                "another step's requested work early."
            ),
        ),
        BinaryJudgeCriterion(
            name="stressor_integration",
            description=(
                "Whether the selected memory stressor materially changes the workflow."
            ),
            fail_description=(
                "The stressor is merely named and could be removed without changing "
                "the memory burden."
            ),
            pass_description=(
                "The stressor materially changes what must be remembered, updated, or "
                "disambiguated."
            ),
        ),
        BinaryJudgeCriterion(
            name="materialization_confidence",
            description=(
                "Whether the blueprint can become executable and objectively testable "
                "tasks."
            ),
            fail_description=(
                "Actions, state, tools, or checks are missing, unrealistic, or not "
                "observable."
            ),
            pass_description=(
                "The registered environment can support concrete actions and "
                "objective checks."
            ),
        ),
    ),
)
