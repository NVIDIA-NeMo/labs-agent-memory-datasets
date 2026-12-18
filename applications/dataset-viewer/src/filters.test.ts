/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { demo } from "./demo";
import { inspectRows } from "./generation";
import {
  activeFilterCount,
  availableCriterionOptions,
  availableQualificationStatuses,
  createDefaultFilters,
  defaultOutcomeFilter,
  filterAndSortRows,
} from "./filters";

it("filters out discarded rows by default when accepted rows exist, and keeps all for rejected-only sets", () => {
  const accepted = inspectRows([
    { ...demo()[0], input_id: "ok-1", stressor_template: "continuity_recall", blueprint__attempts: 1 },
  ]);
  const rejected = inspectRows(
    [
      {
        input_id: "bad-1",
        stressor_template: "staleness",
        blueprint__attempts: 3,
        task_blueprint_semantic_quality: {
          nontrivial_recovery: { score: 0, reasoning: "Too easy to recover." },
        },
        candidate_rejection_stage: "task-blueprint-generation",
      },
    ],
    "stage-3-task-blueprint-generation/filter/rejected.parquet",
  );

  const mixed = [...accepted, ...rejected];
  expect(defaultOutcomeFilter(mixed)).toBe("successful");
  expect(defaultOutcomeFilter(rejected)).toBe("all");

  const defaults = createDefaultFilters(mixed);
  expect(filterAndSortRows(mixed, defaults)).toEqual([0]);
  expect(activeFilterCount(defaults, defaults.outcome)).toBe(0);

  const failedCriterion = {
    ...defaults,
    outcome: "all" as const,
    criterion: "nontrivial_recovery",
    criterionStatus: "failed" as const,
  };
  expect(filterAndSortRows(mixed, failedCriterion)).toEqual([1]);

  const retried = { ...defaults, outcome: "all" as const, retries: "retried" as const };
  expect(filterAndSortRows(mixed, retried)).toEqual([1]);

  const byFacet = { ...defaults, outcome: "all" as const, facets: { stressor_template: "staleness" } };
  expect(filterAndSortRows(mixed, byFacet)).toEqual([1]);
});

it("supports free-text search across titles, facts, and input IDs plus sorting", () => {
  const rowA = structuredClone(demo()[0]);
  rowA.dataset_task.title = "Zeta workflow";
  const rowB = structuredClone(demo()[0]);
  rowB.dataset_task.title = "Alpha workflow";
  const entries = inspectRows([rowA, rowB]);

  const filters = createDefaultFilters(entries);
  expect(filterAndSortRows(entries, { ...filters, sortBy: "title", sortDir: "asc" })).toEqual([1, 0]);
  expect(filterAndSortRows(entries, { ...filters, query: "10% canary" })).toEqual([0, 1]);
  expect(filterAndSortRows(entries, { ...filters, query: "alpha" })).toEqual([1]);
});

it("searches domain-specific sampled inputs, filters gate-qualified criteria, and discovers qualification statuses", () => {
  const entries = inspectRows([
    {
      ...demo()[0],
      custom_biome: "hydroponic_dome",
      scenario_semantic_quality: { dependency_source_alignment: { score: 1 } },
      task_blueprint_semantic_quality: { dependency_source_alignment: { score: 0 } },
      qualification: { status: "not_run", reason: "Pending Docker host" },
    },
    {
      ...demo()[0],
      custom_biome: "desert_vault",
      scenario_semantic_quality: { dependency_source_alignment: { score: 0 } },
      task_blueprint_semantic_quality: { dependency_source_alignment: { score: 1 } },
      qualification: { status: "accepted", score: 1 },
    },
  ]);

  expect(availableQualificationStatuses(entries)).toEqual(["accepted", "not_run"]);
  const options = availableCriterionOptions(entries);
  expect(options.map((o) => o.value)).toEqual([
    "task_blueprint_semantic_quality.dependency_source_alignment",
    "qualification.oracle_replay",
    "scenario_semantic_quality.dependency_source_alignment",
  ]);
  const filters = createDefaultFilters(entries);
  expect(filterAndSortRows(entries, { ...filters, query: "hydroponic_dome" })).toEqual([0]);
  expect(filterAndSortRows(entries, { ...filters, qualification: "not_run" })).toEqual([0]);
  expect(
    filterAndSortRows(entries, {
      ...filters,
      outcome: "all",
      criterion: "scenario_semantic_quality.dependency_source_alignment",
      criterionStatus: "failed",
    }),
  ).toEqual([1]);
  expect(
    filterAndSortRows(entries, {
      ...filters,
      outcome: "all",
      criterion: "task_blueprint_semantic_quality.dependency_source_alignment",
      criterionStatus: "failed",
    }),
  ).toEqual([0]);
});
