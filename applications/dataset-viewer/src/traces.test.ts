/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { componentTraces, traceMessages } from "./traces";

it("groups generation, judge, server, and verifier columns by component", () => {
  const row = {
    dataset_task: { steps: [{ step_id: "step-a" }, { step_id: "step-b" }] },
    scenario_description__trace: [],
    scenario_semantic_quality__trace: [],
    blueprint__trace: [],
    task_blueprint_semantic_quality__trace: [],
    dataset_task__trace: [],
    task_semantic_quality__trace: [],
    tool_state__crm__trace: [],
    tool_state__tickets__trace: [],
    verifier__trace: [],
    verifier_checks__trace: [],
    "verifier_oracles__step-b__trace": [],
    verifier_oracles__unknown__trace: [],
    blueprint__reasoning_content: "Extracted reasoning",
    blueprint_extra__trace: [],
  };
  expect(componentTraces(row, "scenario_description").map((t) => t.column)).toEqual([
    "scenario_description__trace",
    "scenario_semantic_quality__trace",
  ]);
  expect(componentTraces(row, "blueprint").map((t) => t.column)).toEqual([
    "blueprint__trace",
    "task_blueprint_semantic_quality__trace",
  ]);
  expect(componentTraces(row, "dataset_task").map((t) => t.column)).toEqual([
    "dataset_task__trace",
    "task_semantic_quality__trace",
  ]);
  expect(componentTraces(row, "tool_state").map((t) => t.label)).toEqual([
    "Generation · crm",
    "Generation · tickets",
  ]);
  expect(componentTraces(row, "verifier").map((t) => t.label)).toEqual([
    "Generation",
    "Checks",
    "Oracle · Step 2",
    "Oracle · unknown",
  ]);
});

it("omits missing and null traces but preserves empty and malformed traces for inspection", () => {
  const row = {
    blueprint__trace: null,
    task_blueprint_semantic_quality__trace: undefined,
    tool_state__trace: [],
    verifier_checks__trace: "broken JSON",
  };
  expect(componentTraces(row, "scenario_description")).toEqual([]);
  expect(componentTraces(row, "blueprint")).toEqual([]);
  expect(componentTraces(row, "tool_state")[0].value).toEqual([]);
  expect(componentTraces(row, "verifier")[0].value).toBe("broken JSON");
});

it("reads native message lists and JSON strings without changing the stored trace", () => {
  const messages = [
    {
      role: "assistant",
      content: [{ type: "text", text: "Done" }],
      extra: true,
    },
  ];
  expect(traceMessages(messages)).toBe(messages);
  const value = JSON.stringify(messages);
  const row = { dataset_task__trace: value };
  expect(traceMessages(componentTraces(row, "dataset_task")[0].value)).toEqual(messages);
  expect(row.dataset_task__trace).toBe(value);
  expect(traceMessages([])).toEqual([]);
  for (const invalid of ["broken", "{}", {}, null, 3]) expect(traceMessages(invalid)).toBeNull();
});
