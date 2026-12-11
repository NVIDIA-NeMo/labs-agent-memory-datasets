/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { inspectRows } from "./generation";
import { blueprintStepIssues, referencedSteps, taskStepIssues } from "./taskStepIssues";

it("locates explicit one-based step references, lists, and ranges within the task", () => {
  expect(referencedSteps("Step 15 restates the policy.", 20)).toEqual([15]);
  expect(referencedSteps("Steps 2, 5 and 15; steps 7–9; step #3; steps 10 through 12.", 20)).toEqual([
    2, 3, 5, 7, 8, 9, 10, 11, 12, 15,
  ]);
  expect(referencedSteps("Step 0, step 99, and all 20 generated user steps.", 20)).toEqual([]);
  expect(referencedSteps("The task restates the earlier policy.", 20)).toEqual([]);
});

it("attaches the failing task criterion to the cited step instead of passing judge commentary", () => {
  const explanation = "Step 15 restates the external write policy instead of requiring recall.";
  const entry = inspectRows([
    {
      dataset_task: { steps: Array.from({ length: 20 }, () => ({})) },
      candidate_rejection_stage: "task-semantic-gate",
      candidate_rejection_criteria: JSON.stringify([
        {
          column: "task_semantic_quality.dependency_non_leakage.score",
          explanation,
        },
      ]),
      task_semantic_quality: { progression: { score: 1, reasoning: "Step 3 is correct." } },
    },
  ])[0];
  expect([...taskStepIssues(entry)]).toEqual([[15, [explanation]]]);
});

it("uses legacy rejection details and leaves unreferenced steps unmarked", () => {
  const entry = inspectRows([
    {
      dataset_task: { steps: [{}, {}] },
      candidate_rejection_stage: "task-semantic-gate",
      candidate_rejection_detail: "Step 2 repeats the fact from step 1.",
    },
  ])[0];
  expect([...taskStepIssues(entry).keys()]).toEqual([1, 2]);
  entry.row.candidate_rejection_detail = "The task does not require memory.";
  expect(taskStepIssues(entry).size).toBe(0);
  entry.stage = "task-blueprint-semantic-gate";
  entry.row.candidate_rejection_detail = "Step 2 has an invalid brief.";
  expect(taskStepIssues(entry).size).toBe(0);
});

it("highlights blueprint briefs using blueprint gate and validation evidence", () => {
  const entry = inspectRows([
    {
      blueprint: { step_briefs: [{}, {}, {}] },
      candidate_rejection_stage: "task-blueprint-semantic-gate",
      candidate_rejection_criteria: [
        { column: "task_blueprint_semantic_quality.memory.score", explanation: "Step 3 restates the fact." },
      ],
    },
  ])[0];
  expect([...blueprintStepIssues(entry)]).toEqual([[3, ["Step 3 restates the fact."]]]);
  expect(taskStepIssues(entry).size).toBe(0);
  const invalid = inspectRows([
    {
      blueprint: { step_briefs: [{}, {}] },
      task_blueprint_validation: {
        is_valid: false,
        rejection_detail: "Step 2 has inconsistent dependency IDs.",
      },
    },
  ])[0];
  expect([...blueprintStepIssues(invalid)]).toEqual([[2, ["Step 2 has inconsistent dependency IDs."]]]);
});
