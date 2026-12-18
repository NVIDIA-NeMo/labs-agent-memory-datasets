/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { rowAttempts } from "./attempts";
import { extractRowInputs } from "./facets";
import {
  qualificationSummary,
  record,
  rowIdentifier,
  rowTitle,
  type InspectedRow,
  type RowOutcome,
} from "./generation";
import { extractJudgeSummaries, rowJudgeCriteriaMap } from "./judges";
import { rowHasTraces } from "./traces";

export type OutcomeFilter = "all" | RowOutcome;
export type RetryFilter = "all" | "retried" | "first_try";
export type TraceFilter = "all" | "yes" | "no";
export type QualificationFilter = string;
export type SortField = "index" | "title" | "steps" | "facts" | "attempts" | "status";
export type SortDirection = "asc" | "desc";

export interface RowFilters {
  outcome: OutcomeFilter;
  stage: string;
  criterion: string;
  criterionStatus: "failed" | "passed" | "any";
  retries: RetryFilter;
  hasTraces: TraceFilter;
  qualification: QualificationFilter;
  facets: Record<string, string>;
  query: string;
  sortBy: SortField;
  sortDir: SortDirection;
}

/** Default to showing accepted rows (filtering out discarded rows) whenever accepted rows exist. */
export function defaultOutcomeFilter(entries: InspectedRow[]): OutcomeFilter {
  return entries.some((e) => e.outcome === "successful") ? "successful" : "all";
}

export function createDefaultFilters(entries: InspectedRow[]): RowFilters {
  return {
    outcome: defaultOutcomeFilter(entries),
    stage: "all",
    criterion: "all",
    criterionStatus: "failed",
    retries: "all",
    hasTraces: "all",
    qualification: "all",
    facets: {},
    query: "",
    sortBy: "index",
    sortDir: "asc",
  };
}

export function maxRowAttempts(entry: InspectedRow): number {
  let max = 0;
  for (const { attempts } of rowAttempts(entry.row)) {
    if (attempts !== null && attempts > max) max = attempts;
  }
  return max;
}

function rowStepCount(entry: InspectedRow): number {
  const steps = record(entry.row.dataset_task).steps;
  if (Array.isArray(steps)) return steps.length;
  const briefs = record(entry.row.blueprint).step_briefs;
  return Array.isArray(briefs) ? briefs.length : 0;
}

function rowFactCount(entry: InspectedRow): number {
  const deps = record(entry.row.blueprint).dependencies;
  return Array.isArray(deps) ? deps.length : 0;
}

function matchesSearch(entry: InspectedRow, index: number, needle: string): boolean {
  const { row } = entry;
  const { core, domain } = extractRowInputs(row);
  const qual = qualificationSummary(row);
  const haystacks: string[] = [
    rowTitle(row, index),
    rowIdentifier(row, index),
    String(record(row.dataset_task).description ?? ""),
    String(record(row.blueprint).description ?? ""),
    String(row.scenario_description ?? ""),
    String(row.candidate_rejection_reason ?? ""),
    String(row.candidate_rejection_detail ?? ""),
    ...(qual ? [qual.status, qual.reason ?? ""] : []),
    ...core.map((item) => item.value),
    ...domain.map((item) => item.value),
  ];
  const steps = record(row.dataset_task).steps;
  if (Array.isArray(steps)) {
    for (const s of steps) {
      const step = record(s);
      haystacks.push(String(step.name ?? ""));
      const turns = record(step.workload).user_turns;
      if (Array.isArray(turns)) haystacks.push(...turns.map(String));
    }
  }
  const deps = record(row.blueprint).dependencies;
  if (Array.isArray(deps)) {
    for (const d of deps) haystacks.push(String(record(d).fact ?? ""));
  }
  return haystacks.some((text) => text.toLowerCase().includes(needle));
}

const outcomeOrder: Record<RowOutcome, number> = {
  successful: 0,
  pending: 1,
  rejected: 2,
};

export function filterAndSortRows(entries: InspectedRow[], filters: RowFilters): number[] {
  const needle = filters.query.trim().toLowerCase();
  const facetEntries = Object.entries(filters.facets).filter(([, value]) => value && value !== "all");

  const indices: number[] = [];
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    if (filters.outcome !== "all" && entry.outcome !== filters.outcome) continue;
    if (filters.stage !== "all" && entry.stage !== filters.stage) continue;

    if (filters.criterion !== "all") {
      const criteriaMap = rowJudgeCriteriaMap(entry);
      if (!criteriaMap.has(filters.criterion)) continue;
      const passed = criteriaMap.get(filters.criterion);
      if (filters.criterionStatus === "failed" && passed !== false) continue;
      if (filters.criterionStatus === "passed" && passed !== true) continue;
    }

    if (filters.retries !== "all") {
      const maxAtt = maxRowAttempts(entry);
      if (filters.retries === "retried" && maxAtt <= 1) continue;
      if (filters.retries === "first_try" && maxAtt !== 1) continue;
    }

    if (filters.hasTraces !== "all") {
      const has = rowHasTraces(entry.row);
      if (filters.hasTraces === "yes" && !has) continue;
      if (filters.hasTraces === "no" && has) continue;
    }

    if (filters.qualification !== "all") {
      const qual = qualificationSummary(entry.row);
      if (!qual || qual.status !== filters.qualification) continue;
    }

    if (facetEntries.length) {
      let ok = true;
      for (const [key, value] of facetEntries) {
        if (String(entry.row[key] ?? "") !== value) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
    }

    if (needle && !matchesSearch(entry, i, needle)) continue;
    indices.push(i);
  }

  const dir = filters.sortDir === "desc" ? -1 : 1;
  indices.sort((a, b) => {
    let cmp = 0;
    switch (filters.sortBy) {
      case "title":
        cmp = rowTitle(entries[a].row, a).localeCompare(rowTitle(entries[b].row, b));
        break;
      case "steps":
        cmp = rowStepCount(entries[a]) - rowStepCount(entries[b]);
        break;
      case "facts":
        cmp = rowFactCount(entries[a]) - rowFactCount(entries[b]);
        break;
      case "attempts":
        cmp = maxRowAttempts(entries[a]) - maxRowAttempts(entries[b]);
        break;
      case "status":
        cmp = outcomeOrder[entries[a].outcome] - outcomeOrder[entries[b].outcome];
        break;
      case "index":
      default:
        cmp = a - b;
        break;
    }
    return cmp !== 0 ? cmp * dir : a - b;
  });
  return indices;
}

export function activeFilterCount(filters: RowFilters, defaultOutcome: OutcomeFilter): number {
  let count = 0;
  if (filters.outcome !== defaultOutcome) count++;
  if (filters.stage !== "all") count++;
  if (filters.criterion !== "all") count++;
  if (filters.retries !== "all") count++;
  if (filters.hasTraces !== "all") count++;
  if (filters.qualification !== "all") count++;
  if (filters.query.trim()) count++;
  for (const val of Object.values(filters.facets)) {
    if (val && val !== "all") count++;
  }
  return count;
}

export function availableStages(entries: InspectedRow[]): string[] {
  return [...new Set(entries.map((e) => e.stage).filter(Boolean))].sort();
}

export interface CriterionFilterOption {
  value: string;
  name: string;
  stageLabel: string;
  label: string;
}

export function availableCriteria(entries: InspectedRow[]): string[] {
  const names = new Set<string>();
  for (const entry of entries) {
    for (const key of rowJudgeCriteriaMap(entry).keys()) {
      if (!key.includes(".")) names.add(key);
    }
  }
  return [...names].sort();
}

/** Return gate-qualified criterion options so shared names across gates (e.g. dependency_source_alignment) never collide. */
export function availableCriterionOptions(entries: InspectedRow[]): CriterionFilterOption[] {
  const byKey = new Map<string, { name: string; stageLabel: string }>();
  for (const entry of entries) {
    for (const summary of extractJudgeSummaries(entry)) {
      const shortStage = summary.label.replace(/\s+judge$/i, "");
      for (const criterion of summary.criteria) {
        if (!byKey.has(criterion.key)) {
          byKey.set(criterion.key, { name: criterion.name, stageLabel: shortStage });
        }
      }
    }
  }
  return [...byKey.entries()]
    .map(([value, info]) => ({
      value,
      name: info.name,
      stageLabel: info.stageLabel,
      label: `${info.stageLabel} · ${info.name.replaceAll("_", " ")}`,
    }))
    .sort((a, b) => a.label.localeCompare(b.label));
}

export function availableQualificationStatuses(entries: InspectedRow[]): string[] {
  const statuses = new Set<string>();
  for (const entry of entries) {
    const qual = qualificationSummary(entry.row);
    if (qual?.status) statuses.add(qual.status);
  }
  return [...statuses].sort();
}
