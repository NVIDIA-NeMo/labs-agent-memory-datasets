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
  component?: string;
}

export interface ReasoningContentEntry {
  column: string;
  label: string;
  component: string;
  text: string;
}

export interface TraceAttemptMessage {
  index: number;
  attempt: number;
  kind: "system" | "initial_prompt" | "correction" | "assistant" | "tool" | "other";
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
    return [{ column, label: name ? `${roots[root]} · ${name}` : roots[root], value, component }];
  });
}

const componentOrder = [
  ["scenario_description", "Scenario"],
  ["blueprint", "Blueprint"],
  ["dataset_task", "Task"],
  ["tool_state", "Initial state"],
  ["verifier", "Verifier"],
] as const;

export interface GroupedTraces {
  component: string;
  label: string;
  traces: ComponentTrace[];
}

/** Discover all `*__trace` columns on a row, grouping known stages first and preserving any unknown ones. */
export function allRowTraces(row: RecordRow): GroupedTraces[] {
  const seen = new Set<string>();
  const groups: GroupedTraces[] = [];
  for (const [component, label] of componentOrder) {
    const traces = componentTraces(row, component);
    if (traces.length) {
      traces.forEach((t) => seen.add(t.column));
      groups.push({ component, label, traces });
    }
  }
  const other: ComponentTrace[] = Object.entries(row).flatMap(([column, value]) => {
    if (!column.endsWith("__trace") || value == null || seen.has(column)) return [];
    const base = column.slice(0, -"__trace".length).replaceAll("__", " · ");
    return [{ column, label: base, value, component: "other" }];
  });
  if (other.length) groups.push({ component: "other", label: "Other traces", traces: other });
  return groups;
}

/** Discover extracted `*__reasoning_content` columns (e.g. `blueprint__reasoning_content`). */
export function rowReasoningContents(row: RecordRow): ReasoningContentEntry[] {
  return Object.entries(row).flatMap(([column, value]) => {
    if (!column.endsWith("__reasoning_content") || typeof value !== "string" || !value.trim()) return [];
    const rawName = column.slice(0, -"__reasoning_content".length);
    const [root, ...names] = rawName.split("__");
    let component = "other";
    let label = rawName.replaceAll("__", " · ");
    for (const [comp, compLabel] of componentOrder) {
      if (Object.hasOwn(sources[comp] ?? {}, root)) {
        component = comp;
        const base = sources[comp][root];
        label = names.length ? `${compLabel} · ${base} (${names.join(" · ")})` : `${compLabel} · ${base}`;
        break;
      }
    }
    return [{ column, label, component, text: value }];
  });
}

export function rowHasTraces(row: RecordRow): boolean {
  return Object.entries(row).some(
    ([column, value]) =>
      (column.endsWith("__trace") && value != null) ||
      (column.endsWith("__reasoning_content") && typeof value === "string" && value.trim().length > 0),
  );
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

/** Pretty-print JSON objects/arrays embedded in text responses while leaving plain prose untouched. */
export function prettyJsonText(text: string): { formatted: string; isJson: boolean } {
  const trimmed = text.trim();
  if (!(trimmed.startsWith("{") || trimmed.startsWith("["))) return { formatted: text, isJson: false };
  try {
    return { formatted: JSON.stringify(JSON.parse(trimmed), null, 2), isJson: true };
  } catch {
    return { formatted: text, isJson: false };
  }
}

function messageTextSnippet(value: unknown): string {
  const msg = record(value);
  if (typeof msg.content === "string") return msg.content;
  if (Array.isArray(msg.content)) {
    return msg.content
      .map((part) => (typeof part === "string" ? part : typeof record(part).text === "string" ? String(record(part).text) : ""))
      .join("\n");
  }
  return "";
}

/** Group conversation messages into logical attempts and highlight correction/feedback turns. */
export function groupTraceAttempts(messages: unknown[]): TraceAttemptMessage[] {
  let attempt = 1;
  let seenInitialUser = false;
  let seenAssistant = false;
  return messages.map((value, index) => {
    const role = String(record(value).role ?? "");
    if (role === "system") {
      return { index, attempt, kind: "system", value };
    }
    if (role === "user") {
      const text = messageTextSnippet(value);
      const looksLikeCorrection =
        seenAssistant ||
        /revise the previous candidate|failed judge criteria|validation error|fix the following/i.test(text);
      if (!seenInitialUser && !looksLikeCorrection) {
        seenInitialUser = true;
        return { index, attempt, kind: "initial_prompt", value };
      }
      if (seenAssistant) attempt += 1;
      return { index, attempt, kind: "correction", value };
    }
    if (role === "assistant") {
      seenAssistant = true;
      return { index, attempt, kind: "assistant", value };
    }
    if (role === "tool") {
      return { index, attempt, kind: "tool", value };
    }
    return { index, attempt, kind: "other", value };
  });
}
