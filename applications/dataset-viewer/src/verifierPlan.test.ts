/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { inspectRows } from "./generation";
import { oracleArguments, verifierPlan } from "./verifierPlan";
import { verifierStepIssues } from "./taskStepIssues";

it("joins verifier entries by step ID, orders them by task position, and reports missing or unmatched entries", () => {
  const plan = verifierPlan({
    dataset_task: {
      steps: [{ step_id: "a", name: "Establish" }, { step_id: "b", name: "Recall" }, { step_id: "c" }],
    },
    verifier: { steps: [{ step_id: "b" }, { step_id: "unknown" }, { step_id: "a" }] },
  });
  expect(plan.steps.map(({ id, number, title }) => ({ id, number, title }))).toEqual([
    { id: "a", number: 1, title: "Establish" },
    { id: "b", number: 2, title: "Recall" },
    { id: "unknown", number: null, title: "Unmatched task step" },
  ]);
  expect(plan.missing).toEqual([3]);
  expect(verifierPlan({ verifier: { steps: [{ step_id: "a" }] } }).steps[0].number).toBe(1);
  expect(verifierPlan({}).steps).toEqual([]);
});

it("decodes oracle arguments while preserving malformed JSON and distinguishing absent arguments", () => {
  const value = { active: false, count: 0, owner: null, tags: ["internal"] };
  expect(oracleArguments({ arguments_json: JSON.stringify(value) })).toEqual({
    present: true,
    value,
    invalid: false,
  });
  expect(oracleArguments({ arguments: value }).value).toEqual(value);
  expect(oracleArguments({ arguments_json: "{" })).toEqual({ present: true, value: "{", invalid: true });
  expect(oracleArguments({})).toEqual({ present: false, value: undefined, invalid: false });
  expect(oracleArguments({ arguments_json: "null" }).value).toBeNull();
});

it("attaches verifier rejection explanations to the referenced task step", () => {
  const entry = inspectRows([
    {
      dataset_task: { steps: [{ step_id: "a" }, { step_id: "b" }] },
      verifier: { steps: [{ step_id: "b" }, { step_id: "a" }] },
      candidate_rejection_stage: "verifier",
      candidate_rejection_criteria: [
        { column: "verifier.validation", explanation: "Step 2 has an invalid oracle call." },
      ],
    },
  ])[0];
  expect([...verifierStepIssues(entry)]).toEqual([[2, ["Step 2 has an invalid oracle call."]]]);
});
