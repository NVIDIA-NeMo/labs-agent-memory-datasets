/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { attemptCount } from "./attempts";
import { qualificationSummary, record, rejectionCriteria, type InspectedRow, type RecordRow } from "./generation";
import { referencedSteps } from "./taskStepIssues";

export interface JudgeCriterionResult {
  key: string;
  name: string;
  label: string;
  score: number | null;
  minScore: number | null;
  passed: boolean | null;
  reasoning: string | null;
  error: string | null;
  referencedSteps: number[];
}

export interface StageJudgeSummary {
  stageKey: string;
  label: string;
  column: string;
  component: string | null;
  producingColumn: string | null;
  attempts: number | null;
  status: "passed" | "failed" | "unknown";
  passedCount: number;
  failedCount: number;
  totalCount: number;
  criteria: JudgeCriterionResult[];
}

export interface JudgeStepMention {
  stageLabel: string;
  criterionName: string;
  criterionLabel: string;
  passed: boolean | null;
  reasoning: string;
}

const KNOWN_JUDGES: {
  column: string;
  stageKey: string;
  label: string;
  component: string;
  producingColumn: string;
  binaryRubric: boolean;
}[] = [
  {
    column: "scenario_semantic_quality",
    stageKey: "scenario",
    label: "Scenario judge",
    component: "scenario_description",
    producingColumn: "scenario_description",
    binaryRubric: true,
  },
  {
    column: "task_blueprint_semantic_quality",
    stageKey: "blueprint",
    label: "Blueprint judge",
    component: "blueprint",
    producingColumn: "blueprint",
    binaryRubric: true,
  },
  {
    column: "task_semantic_quality",
    stageKey: "task",
    label: "Task judge",
    component: "dataset_task",
    producingColumn: "dataset_task",
    binaryRubric: true,
  },
];

function inferJudgeComponent(column: string): {
  component: string | null;
  producingColumn: string | null;
} {
  if (/^scenario(?:_|$)/.test(column)) {
    return { component: "scenario_description", producingColumn: "scenario_description" };
  }
  if (/^(?:task_)?blueprint(?:_|$)/.test(column)) {
    return { component: "blueprint", producingColumn: "blueprint" };
  }
  if (/^(?:dataset_)?task(?:_|$)/.test(column)) {
    return { component: "dataset_task", producingColumn: "dataset_task" };
  }
  if (/^(?:environment|tool_state)(?:_|$)/.test(column)) {
    return { component: "tool_state", producingColumn: "tool_state" };
  }
  if (/^verifier(?:_|$)/.test(column)) {
    return { component: "verifier", producingColumn: "verifier" };
  }
  return { component: null, producingColumn: null };
}

/** Map a metrics.json gate or scorecard label to its canonical judge column when known. */
export function judgeColumnForGate(gate: string): string | null {
  const lower = gate.toLowerCase();
  if (lower.includes("blueprint") && lower.includes("validation")) return "task_blueprint_validation";
  if (lower.includes("blueprint")) return "task_blueprint_semantic_quality";
  if (lower.includes("scenario")) return "scenario_semantic_quality";
  if (lower.includes("qualification")) return "qualification";
  if (lower.includes("task")) return "task_semantic_quality";
  return null;
}

function humanize(name: string): string {
  return name.replaceAll("_", " ").replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function stepCountForRow(row: RecordRow): number {
  const taskSteps = record(row.dataset_task).steps;
  if (Array.isArray(taskSteps) && taskSteps.length) return taskSteps.length;
  const briefs = record(row.blueprint).step_briefs;
  if (Array.isArray(briefs) && briefs.length) return briefs.length;
  return 0;
}

function isJudgeObject(value: unknown): value is RecordRow {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const entries = Object.values(value);
  if (!entries.length) return false;
  return entries.some(
    (entry) =>
      entry !== null &&
      typeof entry === "object" &&
      !Array.isArray(entry) &&
      ("score" in entry || "reasoning" in entry),
  );
}

/**
 * Extract all judge scorecards on a row—for both accepted and rejected rows—merging in
 * threshold/error metadata from `candidate_rejection_criteria`, legacy blueprint validation,
 * and qualification outcomes.
 */
export function extractJudgeSummaries(entry: InspectedRow): StageJudgeSummary[] {
  const { row } = entry;
  const stepCount = stepCountForRow(row);
  const rawRejections = rejectionCriteria(row);
  const matchedRejections = new Set<number>();
  const summaries: StageJudgeSummary[] = [];
  const seenColumns = new Set<string>();

  const buildFromObject = (
    column: string,
    stageKey: string,
    label: string,
    component: string | null,
    producingColumn: string | null,
    value: RecordRow,
    binaryRubric: boolean,
  ): StageJudgeSummary => {
    const criteria: JudgeCriterionResult[] = [];
    for (const [name, raw] of Object.entries(value)) {
      const item = record(raw);
      const rawScore = item.score;
      const numericScore =
        typeof rawScore === "number" && Number.isFinite(rawScore)
          ? rawScore
          : typeof rawScore === "boolean"
            ? rawScore
              ? 1
              : 0
            : null;
      const stageCol = entry.stage ? judgeColumnForGate(entry.stage) : null;
      const rejIdx = rawRejections.findIndex((r, i) => {
        if (matchedRejections.has(i)) return false;
        const rejCol = typeof r.column === "string" ? r.column.trim() : "";
        if (rejCol) {
          return rejCol === `${column}.${name}.score` || rejCol === `${column}.${name}`;
        }
        return String(r.name ?? "") === name && (!stageCol || stageCol === column);
      });
      const rej = rejIdx >= 0 ? rawRejections[rejIdx] : null;
      if (rejIdx >= 0) matchedRejections.add(rejIdx);

      const minScore =
        typeof rej?.min_score === "number"
          ? rej.min_score
          : typeof item.min_score === "number"
            ? item.min_score
            : null;
      const error = typeof rej?.error === "string" && rej.error.trim() ? rej.error.trim() : null;
      const reasoningRaw = item.reasoning ?? rej?.explanation;
      const reasoning =
        typeof reasoningRaw === "string" && reasoningRaw.trim() ? reasoningRaw.trim() : null;
      const passed =
        rej !== null
          ? false
          : numericScore !== null
            ? minScore !== null
              ? numericScore >= minScore
              : binaryRubric
                ? numericScore >= 1
                : null
            : null;
      const steps =
        stageKey !== "scenario" && component !== "scenario_description"
          ? referencedSteps(reasoning ?? "", stepCount)
          : [];
      criteria.push({
        key: `${column}.${name}`,
        name,
        label: humanize(name),
        score: numericScore,
        minScore,
        passed,
        reasoning,
        error,
        referencedSteps: steps,
      });
    }
    const passedCount = criteria.filter((c) => c.passed === true).length;
    const failedCount = criteria.filter((c) => c.passed === false).length;
    const attempts = producingColumn ? attemptCount(row[`${producingColumn}__attempts`]) : null;
    return {
      stageKey,
      label,
      column,
      component,
      producingColumn,
      attempts,
      status: failedCount > 0 ? "failed" : passedCount > 0 ? "passed" : "unknown",
      passedCount,
      failedCount,
      totalCount: criteria.length,
      criteria,
    };
  };

  for (const meta of KNOWN_JUDGES) {
    if (isJudgeObject(row[meta.column])) {
      seenColumns.add(meta.column);
      summaries.push(
        buildFromObject(
          meta.column,
          meta.stageKey,
          meta.label,
          meta.component,
          meta.producingColumn,
          record(row[meta.column]),
          meta.binaryRubric,
        ),
      );
    }
  }

  // Legacy task_blueprint_validation column
  const bpVal = record(row.task_blueprint_validation);
  if (typeof bpVal.is_valid === "boolean") {
    seenColumns.add("task_blueprint_validation");
    const passed = bpVal.is_valid;
    const detail =
      typeof bpVal.rejection_detail === "string" && bpVal.rejection_detail.trim()
        ? bpVal.rejection_detail.trim()
        : null;
    summaries.push({
      stageKey: "blueprint_validation",
      label: "Blueprint validation",
      column: "task_blueprint_validation",
      component: "blueprint",
      producingColumn: "blueprint",
      attempts: attemptCount(row.blueprint__attempts),
      status: passed ? "passed" : "failed",
      passedCount: passed ? 1 : 0,
      failedCount: passed ? 0 : 1,
      totalCount: 1,
      criteria: [
        {
          key: "task_blueprint_validation.is_valid",
          name: "is_valid",
          label: "Structural validity",
          score: passed ? 1 : 0,
          minScore: 1,
          passed,
          reasoning: detail,
          error: null,
          referencedSteps: referencedSteps(detail ?? "", stepCount),
        },
      ],
    });
  }

  // Auto-detect any custom/additional judge columns
  const ignoredKeys = new Set([
    "blueprint",
    "dataset_task",
    "tool_state",
    "verifier",
    "verifier_checks",
    "verifier_oracles",
    "qualification",
  ]);
  for (const [column, value] of Object.entries(row)) {
    if (
      seenColumns.has(column) ||
      ignoredKeys.has(column) ||
      column.endsWith("__trace") ||
      column.endsWith("__attempts") ||
      column.endsWith("__reasoning_content")
    )
      continue;
    if (isJudgeObject(value)) {
      seenColumns.add(column);
      const inferred = inferJudgeComponent(column);
      summaries.push(
        buildFromObject(
          column,
          column,
          humanize(column),
          inferred.component,
          inferred.producingColumn,
          record(value),
          false,
        ),
      );
    }
  }

  // Include qualification gate if recorded
  const qual = qualificationSummary(row);
  if (qual) {
    const passed = qual.status === "accepted" || qual.score === 1;
    const failed = qual.status === "rejected" || qual.status === "error" || (qual.score !== null && qual.score < 1);
    const rejIdx = rawRejections.findIndex(
      (r, i) => !matchedRejections.has(i) && (String(r.name ?? "") === "oracle_replay" || String(r.column ?? "").startsWith("qualification.")),
    );
    if (rejIdx >= 0) matchedRejections.add(rejIdx);
    summaries.push({
      stageKey: "qualification",
      label: "Qualification (Harbor replay)",
      column: "qualification",
      component: "verifier",
      producingColumn: null,
      attempts: null,
      status: failed ? "failed" : passed ? "passed" : "unknown",
      passedCount: passed ? 1 : 0,
      failedCount: failed ? 1 : 0,
      totalCount: 1,
      criteria: [
        {
          key: "qualification.oracle_replay",
          name: "oracle_replay",
          label: "Oracle replay",
          score: qual.score,
          minScore: 1,
          passed: failed ? false : passed ? true : null,
          reasoning: qual.reason,
          error: qual.status === "error" ? qual.reason : null,
          referencedSteps: referencedSteps(qual.reason ?? "", stepCount),
        },
      ],
    });
  }

  // Unmatched rejection criteria (e.g. rejected row whose raw judge column wasn't persisted)
  const unmatched = rawRejections.filter((_, i) => !matchedRejections.has(i));
  if (unmatched.length) {
    const stageName = entry.stage || String(row.candidate_rejection_stage ?? "Quality gate");
    const criteria: JudgeCriterionResult[] = unmatched.map((r, idx) => {
      const name = String(r.name ?? r.column ?? `criterion_${idx + 1}`);
      const explanation =
        typeof r.explanation === "string" && r.explanation.trim() ? r.explanation.trim() : null;
      const error = typeof r.error === "string" && r.error.trim() ? r.error.trim() : null;
      return {
        key: String(r.column ?? name),
        name,
        label: humanize(name),
        score: typeof r.score === "number" ? r.score : null,
        minScore: typeof r.min_score === "number" ? r.min_score : null,
        passed: false,
        reasoning: explanation,
        error,
        referencedSteps: referencedSteps(explanation ?? error ?? "", stepCount),
      };
    });
    summaries.push({
      stageKey: `rejection:${stageName}`,
      label: `${humanize(stageName.replaceAll("-", "_"))} gate`,
      column: "candidate_rejection_criteria",
      component: null,
      producingColumn: null,
      attempts: null,
      status: "failed",
      passedCount: 0,
      failedCount: criteria.length,
      totalCount: criteria.length,
      criteria,
    });
  } else if (entry.outcome === "rejected" && summaries.every((s) => s.status !== "failed")) {
    const reason = String(row.candidate_rejection_reason ?? "Quality gate rejected this row");
    const detail =
      typeof row.candidate_rejection_detail === "string" && row.candidate_rejection_detail.trim()
        ? row.candidate_rejection_detail.trim()
        : null;
    const stageName = entry.stage || "quality gate";
    summaries.push({
      stageKey: `rejection:${stageName}`,
      label: `${humanize(stageName.replaceAll("-", "_"))} gate`,
      column: "candidate_rejection_reason",
      component: null,
      producingColumn: null,
      attempts: null,
      status: "failed",
      passedCount: 0,
      failedCount: 1,
      totalCount: 1,
      criteria: [
        {
          key: reason,
          name: reason,
          label: humanize(reason),
          score: 0,
          minScore: 1,
          passed: false,
          reasoning: detail,
          error: null,
          referencedSteps: referencedSteps(detail ?? reason, stepCount),
        },
      ],
    });
  }

  return summaries;
}

/** Collect all judge mentions (both passing caveats and failing explanations) keyed by 1-based step index. */
export function allJudgeStepMentions(entry: InspectedRow): Map<number, JudgeStepMention[]> {
  const mentions = new Map<number, JudgeStepMention[]>();
  for (const summary of extractJudgeSummaries(entry)) {
    for (const criterion of summary.criteria) {
      if (!criterion.reasoning && !criterion.error) continue;
      for (const step of criterion.referencedSteps) {
        const list = mentions.get(step) ?? [];
        list.push({
          stageLabel: summary.label,
          criterionName: criterion.name,
          criterionLabel: criterion.label,
          passed: criterion.passed,
          reasoning: criterion.reasoning ?? criterion.error ?? "",
        });
        mentions.set(step, list);
      }
    }
  }
  return mentions;
}

/** Return unique criterion keys (both gate-qualified and bare names) and their pass/fail status for one row. */
export function rowJudgeCriteriaMap(entry: InspectedRow): Map<string, boolean | null> {
  const map = new Map<string, boolean | null>();
  for (const summary of extractJudgeSummaries(entry)) {
    for (const criterion of summary.criteria) {
      map.set(criterion.key, criterion.passed);
      const existing = map.get(criterion.name);
      if (existing === undefined) {
        map.set(criterion.name, criterion.passed);
      } else if (existing === false || criterion.passed === false) {
        map.set(criterion.name, false);
      } else if (existing === null || criterion.passed === null) {
        map.set(criterion.name, null);
      }
    }
  }
  return map;
}
