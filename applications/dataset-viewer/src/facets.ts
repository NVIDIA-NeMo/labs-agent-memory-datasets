/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { rowAttempts } from "./attempts";
import { record, type InspectedRow, type RecordRow } from "./generation";
import { rowHasTraces } from "./traces";

export interface InputEntry {
  key: string;
  label: string;
  value: string;
}

export interface FacetBucket {
  value: string;
  accepted: number;
  rejected: number;
  pending: number;
  total: number;
}

export interface FacetSummary {
  key: string;
  label: string;
  isCore: boolean;
  buckets: FacetBucket[];
}

export interface NumericRangeStats {
  count: number;
  min: number;
  max: number;
  avg: number;
}

export interface DatasetStructureStats {
  totalRows: number;
  acceptedRows: number;
  rejectedRows: number;
  pendingRows: number;
  rowsWithTask: number;
  rowsWithTraces: number;
  rowsWithRetries: number;
  steps: NumericRangeStats | null;
  facts: NumericRangeStats | null;
  recallsPerFact: NumericRangeStats | null;
  checksPerStep: NumericRangeStats | null;
  oracleCallsPerStep: NumericRangeStats | null;
  toolStateChecks: number;
  responseChecks: number;
  otherChecks: number;
}

const CORE_INPUT_KEYS = ["stressor_template", "memory_dependency_source", "n_task_steps"] as const;

const NON_INPUT_KEYS = new Set([
  "input_id",
  "scenario_description",
  "blueprint",
  "dataset_task",
  "tool_state",
  "verifier",
  "verifier_checks",
  "verifier_oracles",
  "scenario_semantic_quality",
  "task_blueprint_semantic_quality",
  "task_blueprint_validation",
  "task_semantic_quality",
  "qualification",
  "candidate_rejection_stage",
  "candidate_rejection_reason",
  "candidate_rejection_detail",
  "candidate_rejection_criteria",
]);

function humanize(name: string): string {
  return name.replaceAll("_", " ").replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function isScalar(value: unknown): value is string | number | boolean {
  return typeof value === "string" || typeof value === "number" || typeof value === "boolean";
}

function isInputColumnName(key: string): boolean {
  if (NON_INPUT_KEYS.has(key)) return false;
  if (
    key.endsWith("__trace") ||
    key.endsWith("__attempts") ||
    key.endsWith("__reasoning_content") ||
    key.endsWith("_semantic_quality") ||
    key.startsWith("candidate_rejection_")
  )
    return false;
  return true;
}

/** Extract shared structural inputs and domain-specific sampled inputs from one row. */
export function extractRowInputs(row: RecordRow): { core: InputEntry[]; domain: InputEntry[] } {
  const core: InputEntry[] = [];
  const coreSet = new Set<string>(CORE_INPUT_KEYS);
  for (const key of CORE_INPUT_KEYS) {
    const val = row[key];
    if (isScalar(val) && String(val).trim()) {
      core.push({ key, label: humanize(key), value: String(val) });
    }
  }
  const domain: InputEntry[] = [];
  for (const [key, val] of Object.entries(row)) {
    if (coreSet.has(key) || !isInputColumnName(key)) continue;
    if (isScalar(val) && String(val).trim()) {
      domain.push({ key, label: humanize(key), value: String(val) });
    }
  }
  return { core, domain };
}

/**
 * Summarize low-cardinality sampled input columns across rows, broken down by outcome
 * so reviewers can spot survivorship bias (e.g. a stressor failing disproportionately).
 */
export function summarizeFacets(entries: InspectedRow[], maxUnique = 20): FacetSummary[] {
  if (!entries.length) return [];
  const candidateKeys = new Set<string>();
  for (const { row } of entries) {
    for (const [key, value] of Object.entries(row)) {
      if (!isInputColumnName(key)) continue;
      if (isScalar(value) && String(value).trim()) candidateKeys.add(key);
    }
  }

  const orderedKeys = [
    ...CORE_INPUT_KEYS.filter((k) => candidateKeys.has(k)),
    ...[...candidateKeys].filter((k) => !CORE_INPUT_KEYS.includes(k as (typeof CORE_INPUT_KEYS)[number])).sort(),
  ];

  const summaries: FacetSummary[] = [];
  for (const key of orderedKeys) {
    const buckets = new Map<string, FacetBucket>();
    let longTextCount = 0;
    for (const entry of entries) {
      const raw = entry.row[key];
      if (!isScalar(raw)) continue;
      const value = String(raw).trim();
      if (!value) continue;
      if (value.length > 80) longTextCount++;
      const bucket = buckets.get(value) ?? { value, accepted: 0, rejected: 0, pending: 0, total: 0 };
      bucket.total++;
      if (entry.outcome === "successful") bucket.accepted++;
      else if (entry.outcome === "rejected") bucket.rejected++;
      else bucket.pending++;
      buckets.set(value, bucket);
    }
    const isCore = CORE_INPUT_KEYS.includes(key as (typeof CORE_INPUT_KEYS)[number]);
    // Skip high-cardinality free-text/date-like columns unless they are core structural inputs.
    if (!buckets.size) continue;
    if (!isCore && (buckets.size > maxUnique || longTextCount > entries.length * 0.25)) continue;
    const bucketList = [...buckets.values()];
    const allNumeric = bucketList.every((b) => Number.isFinite(Number(b.value)));
    const sortedBuckets = bucketList.sort((a, b) =>
      allNumeric
        ? Number(a.value) - Number(b.value)
        : b.total - a.total || a.value.localeCompare(b.value),
    );
    summaries.push({
      key,
      label: humanize(key),
      isCore,
      buckets: sortedBuckets,
    });
  }
  return summaries;
}

function rangeStats(values: number[]): NumericRangeStats | null {
  if (!values.length) return null;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { count: values.length, min, max, avg: sum / values.length };
}

/** Summarize aggregate structural statistics for a set of rows. */
export function summarizeStructure(entries: InspectedRow[]): DatasetStructureStats {
  const stepCounts: number[] = [];
  const factCounts: number[] = [];
  const recallsPerFact: number[] = [];
  const checksPerStep: number[] = [];
  const oracleCallsPerStep: number[] = [];
  let acceptedRows = 0;
  let rejectedRows = 0;
  let pendingRows = 0;
  let rowsWithTask = 0;
  let rowsWithTraces = 0;
  let rowsWithRetries = 0;
  let toolStateChecks = 0;
  let responseChecks = 0;
  let otherChecks = 0;

  for (const entry of entries) {
    if (entry.outcome === "successful") acceptedRows++;
    else if (entry.outcome === "rejected") rejectedRows++;
    else pendingRows++;

    const { row } = entry;
    if (rowHasTraces(row)) rowsWithTraces++;
    if (rowAttempts(row).some((a) => a.attempts !== null && a.attempts > 1)) rowsWithRetries++;

    const taskSteps = record(row.dataset_task).steps;
    const briefs = record(row.blueprint).step_briefs;
    const deps = record(row.blueprint).dependencies;
    if (Array.isArray(taskSteps) && taskSteps.length) {
      rowsWithTask++;
      stepCounts.push(taskSteps.length);
    } else if (Array.isArray(briefs) && briefs.length) {
      stepCounts.push(briefs.length);
    }
    if (Array.isArray(deps)) {
      factCounts.push(deps.length);
      for (const dep of deps) {
        const readers = record(dep).read_in_step_indices;
        if (Array.isArray(readers)) recallsPerFact.push(readers.length);
      }
    }
    const verifierSteps = record(row.verifier).steps;
    if (Array.isArray(verifierSteps)) {
      for (const step of verifierSteps) {
        const s = record(step);
        const checks = Array.isArray(s.checks) ? s.checks : [];
        checksPerStep.push(checks.length);
        for (const check of checks) {
          const type = String(record(check).type ?? "");
          if (type === "tool_state") toolStateChecks++;
          else if (type === "agent_response_includes") responseChecks++;
          else otherChecks++;
        }
        const oracle = record(s.oracle);
        if (Array.isArray(oracle.calls)) oracleCallsPerStep.push(oracle.calls.length);
      }
    }
  }

  return {
    totalRows: entries.length,
    acceptedRows,
    rejectedRows,
    pendingRows,
    rowsWithTask,
    rowsWithTraces,
    rowsWithRetries,
    steps: rangeStats(stepCounts),
    facts: rangeStats(factCounts),
    recallsPerFact: rangeStats(recallsPerFact),
    checksPerStep: rangeStats(checksPerStep),
    oracleCallsPerStep: rangeStats(oracleCallsPerStep),
    toolStateChecks,
    responseChecks,
    otherChecks,
  };
}
