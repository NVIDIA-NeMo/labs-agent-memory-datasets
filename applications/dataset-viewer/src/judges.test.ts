/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { inspectRows } from "./generation";
import { allJudgeStepMentions, extractJudgeSummaries, rowJudgeCriteriaMap } from "./judges";

it("extracts full judge scorecards and reasoning for accepted rows", () => {
  const [entry] = inspectRows([
    {
      input_id: "input-1",
      scenario_description: "A scenario",
      scenario_description__attempts: 2,
      scenario_semantic_quality: {
        broad_user_goal: { score: 1, reasoning: "Clear scenario-level goal." },
        non_prescriptive_realization: { score: 1, reasoning: "No concrete entities prescribed." },
      },
      blueprint: {
        title: "Launch plan",
        description: "Test",
        stressors: ["continuity_recall"],
        step_briefs: [{ summary: "S1", key_details: [], write_dependency_ids: [], read_dependency_ids: [] }, { summary: "S2", key_details: [], write_dependency_ids: [], read_dependency_ids: [] }],
        dependencies: [],
      },
      task_blueprint_semantic_quality: {
        cross_step_memory: { score: 1, reasoning: "Step 2 clearly recalls the fact from Step 1." },
      },
      dataset_task: {
        task_id: "t1",
        title: "Launch plan",
        description: "Test",
        stressors: [],
        steps: [
          { step_id: "s1", name: "One", workload: { workload_id: "w1", user_turns: ["Hi"] } },
          { step_id: "s2", name: "Two", workload: { workload_id: "w2", user_turns: ["Bye"] } },
        ],
      },
    },
  ]);

  const summaries = extractJudgeSummaries(entry);
  expect(summaries).toHaveLength(2);
  expect(summaries[0]).toMatchObject({
    stageKey: "scenario",
    status: "passed",
    passedCount: 2,
    failedCount: 0,
    attempts: 2,
  });
  expect(summaries[0].criteria[0].reasoning).toBe("Clear scenario-level goal.");
  expect(summaries[1]).toMatchObject({
    stageKey: "blueprint",
    status: "passed",
    passedCount: 1,
    failedCount: 0,
  });
  expect(summaries[1].criteria[0].referencedSteps).toEqual([1, 2]);

  const mentions = allJudgeStepMentions(entry);
  expect(mentions.get(2)?.[0]).toMatchObject({
    stageLabel: "Blueprint judge",
    criterionName: "cross_step_memory",
    passed: true,
  });
});

it("merges candidate_rejection_criteria into judge scorecards and preserves passing criteria alongside failures", () => {
  const [entry] = inspectRows(
    [
      {
        input_id: "input-2",
        blueprint: { step_briefs: [{}, {}, {}] },
        task_blueprint_semantic_quality: {
          cross_step_memory: { score: 1, reasoning: "Good cross-step dependency." },
          nontrivial_recovery: { score: 0, reasoning: "Step 3 can simply list records." },
        },
        candidate_rejection_stage: "task-blueprint-generation",
        candidate_rejection_criteria: JSON.stringify([
          {
            name: "nontrivial_recovery",
            column: "task_blueprint_semantic_quality.nontrivial_recovery.score",
            score: 0,
            min_score: 1,
            explanation: "Step 3 can simply list records.",
          },
        ]),
      },
    ],
    "stage-3-task-blueprint-generation/filter/rejected.parquet",
  );

  const summaries = extractJudgeSummaries(entry);
  expect(summaries).toHaveLength(1);
  expect(summaries[0]).toMatchObject({
    status: "failed",
    passedCount: 1,
    failedCount: 1,
    totalCount: 2,
  });
  const map = rowJudgeCriteriaMap(entry);
  expect(map.get("cross_step_memory")).toBe(true);
  expect(map.get("nontrivial_recovery")).toBe(false);
});

it("includes qualification gate summaries when qualification is recorded", () => {
  const [entry] = inspectRows([
    {
      input_id: "q-1",
      qualification: {
        status: "rejected",
        score: 0,
        reason: "Step 2 tool_state check failed",
        report: "evidence/candidate-abc/report.json",
      },
      dataset_task: { steps: [{ step_id: "s1" }, { step_id: "s2" }] },
    },
  ]);

  const summaries = extractJudgeSummaries(entry);
  expect(summaries[0]).toMatchObject({
    stageKey: "qualification",
    status: "failed",
    failedCount: 1,
  });
  expect(summaries[0].criteria[0].referencedSteps).toEqual([2]);
});

it("leaves custom judge scores without thresholds as unknown verdict and infers stage components", () => {
  const [entry] = inspectRows([
    {
      input_id: "custom-1",
      dataset_task: { steps: [{ step_id: "s1" }, { step_id: "s2" }] },
      task_custom_rubric: {
        domain_fidelity: { score: 0.6, reasoning: "Step 2 partially follows domain rules." },
      },
      custom_domain_judge: {
        clarity: { score: 4, min_score: 4, reasoning: "Step 1 is clear." },
      },
    },
  ]);

  const summaries = extractJudgeSummaries(entry);
  const taskCustom = summaries.find((s) => s.column === "task_custom_rubric")!;
  expect(taskCustom.component).toBe("dataset_task");
  expect(taskCustom.producingColumn).toBe("dataset_task");
  expect(taskCustom.criteria[0].minScore).toBeNull();
  expect(taskCustom.criteria[0].passed).toBeNull();
  expect(taskCustom.criteria[0].referencedSteps).toEqual([2]);

  const customDomain = summaries.find((s) => s.column === "custom_domain_judge")!;
  expect(customDomain.criteria[0].minScore).toBe(4);
  expect(customDomain.criteria[0].passed).toBe(true);
  expect(customDomain.criteria[0].referencedSteps).toEqual([1]);
});

it("keeps gate-qualified criteria separate when two gates share a criterion name", () => {
  const [entry] = inspectRows([
    {
      input_id: "shared-1",
      scenario_semantic_quality: {
        dependency_source_alignment: { score: 1, reasoning: "Scenario passed." },
      },
      task_blueprint_semantic_quality: {
        dependency_source_alignment: { score: 0, reasoning: "Blueprint failed." },
      },
    },
  ]);

  const map = rowJudgeCriteriaMap(entry);
  expect(map.get("scenario_semantic_quality.dependency_source_alignment")).toBe(true);
  expect(map.get("task_blueprint_semantic_quality.dependency_source_alignment")).toBe(false);
  // Bare-name lookup preserves failures rather than overwriting with whichever gate came last.
  expect(map.get("dependency_source_alignment")).toBe(false);
});

it("does not attribute a blueprint rejection criterion to an earlier passing scenario judge", () => {
  const [entry] = inspectRows([
    {
      input_id: "shared-rej-1",
      scenario_semantic_quality: {
        dependency_source_alignment: { score: 1, reasoning: "Scenario passed." },
      },
      task_blueprint_semantic_quality: {
        dependency_source_alignment: { score: 0, reasoning: "Blueprint failed." },
      },
      candidate_rejection_stage: "blueprint-quality-gate",
      candidate_rejection_criteria: JSON.stringify([
        {
          name: "dependency_source_alignment",
          column: "task_blueprint_semantic_quality.dependency_source_alignment.score",
          score: 0,
          min_score: 1,
          explanation: "Blueprint alignment failed.",
        },
      ]),
    },
  ]);

  const summaries = extractJudgeSummaries(entry);
  const scenario = summaries.find((s) => s.column === "scenario_semantic_quality")!;
  const blueprint = summaries.find((s) => s.column === "task_blueprint_semantic_quality")!;
  expect(scenario.status).toBe("passed");
  expect(scenario.criteria[0].passed).toBe(true);
  expect(blueprint.status).toBe("failed");
  expect(blueprint.criteria[0].passed).toBe(false);
  expect(blueprint.criteria[0].minScore).toBe(1);

  const map = rowJudgeCriteriaMap(entry);
  expect(map.get("scenario_semantic_quality.dependency_source_alignment")).toBe(true);
  expect(map.get("task_blueprint_semantic_quality.dependency_source_alignment")).toBe(false);
});
