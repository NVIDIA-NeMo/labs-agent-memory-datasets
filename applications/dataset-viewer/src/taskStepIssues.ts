/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { contentStatus, record, rejectionCriteria, type InspectedRow } from "./generation";

/** Step references in judge explanations are one-based, like the displayed step numbers. */
export function referencedSteps(text: string, stepCount: number): number[] {
  const found = new Set<number>();
  const references = /\bsteps?\s*#?\s*(\d+(?:(?:\s*(?:,\s*(?:and\s+)?|and|&|to|through|[-–—])\s*)\d+)*)\b/gi;
  for (const match of text.matchAll(references)) {
    for (const part of match[1].split(/\s*(?:,\s*(?:and\s+)?|and|&)\s*/)) {
      const range = part.match(/^(\d+)\s*(?:to|through|[-–—])\s*(\d+)$/);
      const start = Number(range ? range[1] : part);
      const end = Number(range ? range[2] : part);
      for (let step = Math.max(1, start); step <= Math.min(stepCount, end); step++) found.add(step);
    }
  }
  return [...found].sort((a, b) => a - b);
}

export function taskStepIssues(entry: InspectedRow): Map<number, string[]> {
  const steps = record(entry.row.dataset_task).steps;
  return stepIssues(
    entry,
    "dataset_task",
    Array.isArray(steps) ? steps.length : 0,
    /^(task_semantic_quality|dataset_task)\./,
  );
}

export function blueprintStepIssues(entry: InspectedRow): Map<number, string[]> {
  const briefs = record(entry.row.blueprint).step_briefs;
  return stepIssues(
    entry,
    "blueprint",
    Array.isArray(briefs) ? briefs.length : 0,
    /^(task_blueprint_validation|task_blueprint_semantic_quality|blueprint)\./,
  );
}

export function verifierStepIssues(entry: InspectedRow): Map<number, string[]> {
  const tasks = record(entry.row.dataset_task).steps;
  const steps = record(entry.row.verifier).steps;
  return stepIssues(
    entry,
    "verifier",
    Array.isArray(tasks) ? tasks.length : Array.isArray(steps) ? steps.length : 0,
    /^(verifier|verifier_validation|verifier_quality|oracle)\./,
  );
}

function stepIssues(
  entry: InspectedRow,
  field: string,
  stepCount: number,
  columns: RegExp,
): Map<number, string[]> {
  const issues = new Map<number, string[]>();
  if (contentStatus(entry, field) !== "Rejected") return issues;
  const criteria = rejectionCriteria(entry.row).filter(
    (criterion) => !criterion.column || columns.test(String(criterion.column)),
  );
  const validationDetail =
    field === "blueprint" ? record(entry.row.task_blueprint_validation).rejection_detail : undefined;
  const explanations = criteria.length
    ? criteria.map((criterion) => String(criterion.explanation ?? ""))
    : [
        String(
          validationDetail ??
            entry.row.candidate_rejection_detail ??
            entry.row.candidate_rejection_reason ??
            "",
        ),
      ];
  for (const explanation of explanations) {
    for (const step of referencedSteps(explanation, stepCount)) {
      const reasons = issues.get(step) ?? [];
      if (!reasons.includes(explanation)) reasons.push(explanation);
      issues.set(step, reasons);
    }
  }
  return issues;
}
