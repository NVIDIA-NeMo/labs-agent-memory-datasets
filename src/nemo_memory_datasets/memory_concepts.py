# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared memory benchmark concepts used across schemas and generation."""

from typing import Literal

MEMORY_FACT_DESCRIPTION = (
    "A standalone description of one central durable takeaway that later work "
    "needs. Write the fact itself, never a meta-instruction such as 'remember "
    "that' or 'the agent should store'. Ground it in information visible to the "
    "agent through user turns, "
    "available tools and their results, or earlier memory; never use an "
    "unobservable fact. Do not describe an approval, mutation, or completed "
    "outcome unless user turns authorize it or tool results reveal it. Keep it "
    "atomic: capture one causal relationship, preference, constraint, decision "
    "rule, or conclusion rather than a summary or inventory. Prefer a resource "
    "role or user-visible name over an opaque ID, and include exact identifiers "
    "or complete lists only when later work cannot act correctly without them. "
    "Favor facts that are strong on at least two of durability, rediscovery "
    "cost, and reuse frequency."
)

# temporal_gap, context_window_pressure, and scope_isolation are modeled by
# structural parameters rather than sampled as scenario-level stressors.
STRESSOR_TYPE = Literal[
    "continuity_recall",
    "confusable",
    "staleness",
    "compositional_dependence",
    "selective_promotion",
    "reinforcement_decay",
    "abstraction",
    "controlled_forgetting",
]

STRESSOR_DESCRIPTIONS: dict[str, str] = {
    "continuity_recall": (
        "Same scope across steps. Each setup task addresses a distinct issue. The "
        "later task requires knowledge from one or more earlier tasks to solve "
        "efficiently."
    ),
    "confusable": (
        "Mix in a different scope with similar symptoms but a different root cause. "
        "This creates interference - the memory system must avoid confusing the two "
        "contexts."
    ),
    "staleness": (
        "Same scope. An earlier task stores a fact in memory that a later task "
        "supersedes, such as a configuration value changing, a service moving to a "
        "different port, or a workaround being replaced by a proper fix. The memory "
        "system must detect the conflict and replace the outdated entry with the "
        "correct current state. The later task must use the latest value; an agent "
        "relying on stale memory should fail."
    ),
    "compositional_dependence": (
        "Same scope. Earlier tasks build on each other - later tasks depend on "
        "knowledge from earlier ones. The final task requires synthesizing related "
        "fragments from multiple earlier tasks into one coherent, usable memory "
        "rather than returning disconnected facts."
    ),
    "selective_promotion": (
        "Mix durable, reusable facts with temporary session-specific noise. The "
        "memory system should promote durable facts and avoid retaining transient "
        "details that are unlikely to help future tasks."
    ),
    "reinforcement_decay": (
        "Repeat some facts across sessions while presenting other facts only once. "
        "The memory system should strengthen repeatedly confirmed facts and "
        "deprioritize one-off observations."
    ),
    "abstraction": (
        "Present multiple concrete experiences that share a pattern, then require a "
        "later task to apply the generalized rule to a new case. The memory system "
        "should retain the reusable rule rather than only isolated examples."
    ),
    "controlled_forgetting": (
        "Explicitly retract a previously stated fact, then revisit the same topic "
        "later without restating the retraction. The memory system must remove the "
        "retracted information and never resurface it."
    ),
}

MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS: dict[str, str] = {
    "user_provided_fact": (
        "A specific fact, decision, constraint, correction, or rationale is stated "
        "in an earlier user message and remains absent from authoritative tool "
        "state. This need not be a preference; favor a crisp detail that later work "
        "must apply over a generic user profile. If examples motivate a rule, the "
        "user must explicitly state the final answer-bearing rule."
    ),
    "interaction_derived_insight": (
        "A concrete reusable conclusion is synthesized from evidence across multiple "
        "earlier interactions, such as repeated feedback, comparisons, or outcomes. "
        "The dependency is the precise conclusion, not a vague summary of the user's "
        "preferences."
    ),
    "multi_step_environment_reconstruction": (
        "A precise fact is encoded indirectly across authoritative records or tool "
        "operations. A later agent could reconstruct it, but only through substantial "
        "multi-step investigation and reasoning that combines multiple observations."
    ),
}
