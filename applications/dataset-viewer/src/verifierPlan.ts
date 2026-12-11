/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { record, type RecordRow } from "./generation";

export const verifierRecords = (value: unknown): RecordRow[] =>
  Array.isArray(value) ? value.map(record) : [];

export function verifierPlan(row: RecordRow) {
  const tasks = verifierRecords(record(row.dataset_task).steps);
  const steps = verifierRecords(record(row.verifier).steps)
    .map((step, key) => {
      const id = String(step.step_id ?? "");
      const taskIndex = id ? tasks.findIndex((task) => task.step_id === id) : -1;
      return {
        key,
        id,
        step,
        task: taskIndex >= 0 ? tasks[taskIndex] : {},
        number: taskIndex >= 0 ? taskIndex + 1 : tasks.length ? null : key + 1,
        title:
          taskIndex >= 0
            ? String(tasks[taskIndex].name ?? "Untitled step")
            : tasks.length
              ? "Unmatched task step"
              : "Verifier step",
      };
    })
    .sort((a, b) => (a.number ?? Infinity) - (b.number ?? Infinity));
  const ids = new Set(steps.map((step) => step.id));
  return { steps, missing: tasks.flatMap((task, i) => (ids.has(String(task.step_id)) ? [] : [i + 1])) };
}

export function oracleArguments(call: RecordRow): { present: boolean; value: unknown; invalid: boolean } {
  const field = Object.hasOwn(call, "arguments_json") ? "arguments_json" : "arguments";
  if (!Object.hasOwn(call, field)) return { present: false, value: undefined, invalid: false };
  const value = call[field];
  if (field === "arguments_json" && typeof value === "string") {
    try {
      return { present: true, value: JSON.parse(value), invalid: false };
    } catch {
      return { present: true, value, invalid: true };
    }
  }
  return { present: true, value, invalid: false };
}
