/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { demo } from "./demo";
import { inspectRows } from "./generation";
import { extractRowInputs, summarizeFacets, summarizeStructure } from "./facets";

it("extracts core and domain sampled inputs while excluding generated and metadata columns", () => {
  const row = {
    input_id: "input-1",
    stressor_template: "staleness",
    memory_dependency_source: "user_provided_fact",
    n_task_steps: 4,
    operation_family: "kit_allocation",
    operation_variant: "scarce_component",
    scenario_description: "Generated text",
    scenario_description__attempts: 2,
    scenario_description__trace: [],
    blueprint__reasoning_content: "Thinking",
    scenario_semantic_quality: { broad_user_goal: { score: 1 } },
    candidate_rejection_reason: "none",
  };

  const { core, domain } = extractRowInputs(row);
  expect(core.map((e) => [e.key, e.value])).toEqual([
    ["stressor_template", "staleness"],
    ["memory_dependency_source", "user_provided_fact"],
    ["n_task_steps", "4"],
  ]);
  expect(domain.map((e) => [e.key, e.value])).toEqual([
    ["operation_family", "kit_allocation"],
    ["operation_variant", "scarce_component"],
  ]);
});

it("summarizes facet survivorship across accepted and rejected rows", () => {
  const accepted = inspectRows([
    { ...demo()[0], stressor_template: "continuity_recall", operation_family: "kit_allocation" },
    { ...demo()[0], stressor_template: "staleness", operation_family: "dispatch_readiness" },
  ]);
  const rejected = inspectRows(
    [
      {
        input_id: "r1",
        stressor_template: "staleness",
        operation_family: "dispatch_readiness",
        candidate_rejection_stage: "blueprint",
      },
    ],
    "stage-3-blueprint/filter/rejected.parquet",
  );

  const facets = summarizeFacets([...accepted, ...rejected]);
  const stressor = facets.find((f) => f.key === "stressor_template")!;
  expect(stressor.buckets).toEqual([
    { value: "staleness", accepted: 1, rejected: 1, pending: 0, total: 2 },
    { value: "continuity_recall", accepted: 1, rejected: 0, pending: 0, total: 1 },
  ]);
});

it("sorts any numeric domain facet numerically rather than lexicographically", () => {
  const entries = inspectRows([
    { ...demo()[0], horizon_days: 14 },
    { ...demo()[0], horizon_days: 2 },
    { ...demo()[0], horizon_days: 7 },
  ]);
  const horizon = summarizeFacets(entries).find((f) => f.key === "horizon_days")!;
  expect(horizon.buckets.map((b) => b.value)).toEqual(["2", "7", "14"]);
});

it("computes structural dataset aggregates including check split and trace coverage", () => {
  const row = structuredClone(demo()[0]) as Record<string, unknown>;
  row.scenario_description__attempts = 2;
  row.scenario_description__trace = [{ role: "assistant", content: "ok" }];
  (row.verifier as { steps: { checks: Record<string, unknown>[] }[] }).steps[0].checks.push({
    check_id: "state-1",
    type: "tool_state",
    category: "current_instructions",
    description: "SQL check",
    server: "greenhouse",
    query: "SELECT 1",
  });

  const stats = summarizeStructure(inspectRows([row]));
  expect(stats.acceptedRows).toBe(1);
  expect(stats.rowsWithTraces).toBe(1);
  expect(stats.rowsWithRetries).toBe(1);
  expect(stats.steps).toEqual({ count: 1, min: 4, max: 4, avg: 4 });
  expect(stats.facts).toEqual({ count: 1, min: 3, max: 3, avg: 3 });
  expect(stats.toolStateChecks).toBe(1);
  expect(stats.responseChecks).toBe(8);
});
