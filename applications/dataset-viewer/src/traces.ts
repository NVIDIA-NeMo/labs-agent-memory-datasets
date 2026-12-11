/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { record, type RecordRow } from "./generation";

const sources: Record<string, Record<string, string>> = {
  scenario_description: {
    scenario_description: "Generation",
    scenario_semantic_quality: "Judge",
  },
  blueprint: {
    blueprint: "Generation",
    task_blueprint_semantic_quality: "Judge",
  },
  dataset_task: { dataset_task: "Generation", task_semantic_quality: "Judge" },
  tool_state: { tool_state: "Generation" },
  verifier: {
    verifier: "Generation",
    verifier_checks: "Checks",
    verifier_oracles: "Oracle",
  },
};

export interface ComponentTrace {
  column: string;
  label: string;
  value: unknown;
}

/** Associate native single and named trace columns with their generated component. */
export function componentTraces(row: RecordRow, component: string): ComponentTrace[] {
  const roots = sources[component] ?? {};
  return Object.entries(row).flatMap(([column, value]) => {
    if (!column.endsWith("__trace") || value == null) return [];
    const [root, ...names] = column.slice(0, -"__trace".length).split("__");
    if (!Object.hasOwn(roots, root)) return [];
    let name = names.join("__");
    if (root === "verifier_oracles" && name) {
      const steps = record(row.dataset_task).steps;
      const index = Array.isArray(steps) ? steps.findIndex((s) => record(s).step_id === name) : -1;
      if (index >= 0) name = `Step ${index + 1}`;
    }
    return [{ column, label: name ? `${roots[root]} · ${name}` : roots[root], value }];
  });
}

/** Some JSON exports retain a trace as a JSON string. Keep other shapes available as raw data. */
export function traceMessages(value: unknown): unknown[] | null {
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      return null;
    }
  }
  return Array.isArray(value) ? value : null;
}

export function traceText(value: unknown): string {
  return typeof value === "string" ? value : (JSON.stringify(value, null, 2) ?? "");
}
