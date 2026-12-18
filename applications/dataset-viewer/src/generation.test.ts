/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import {
  attemptRows,
  durationSummary,
  finalDataset,
  contentStatus,
  inspectRows,
  jsonValues,
  qualityGateMetrics,
  readParquet,
  outcomeSources,
  percent,
  records,
  rejectionCriteria,
  yieldRows,
  type Generation,
} from "./generation";
import { demo } from "./demo";
import { parquetFixture } from "../testParquet";

function arrayBuffer(buffer: Buffer): ArrayBuffer {
  return buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength) as ArrayBuffer;
}

it("decodes DD Parquet leaves once and preserves JSON-looking text through JSON export", async () => {
  const tool_state = { server: { records: [{ a: 1 }, { b: null }], mixed: [1, "1", false, null, {}], text: ["42", "null", "true", '{"x":1}', "[1]"] } };
  const rows = [{ ...demo()[0], tool_state }];
  const bytes = parquetFixture(rows, { version: 1, columns: { tool_state: [[]] } }, true);
  const restored = await readParquet(arrayBuffer(bytes));
  expect(restored).toEqual(rows);
  expect(JSON.parse(JSON.stringify(restored))).toEqual(rows);
  expect(finalDataset(restored)).toBe(true);
  // No annotation means ordinary text, even when it happens to contain JSON.
  expect(await readParquet(arrayBuffer(parquetFixture([{ text: "42", tool_state: "{}" }])))).toEqual([{ text: "42", tool_state: "{}" }]);
});

it("exports unsafe integer literals in DD JSON leaves as exact decimal strings", async () => {
  // A JS number fixture would round the ID before the Parquet writer ever sees it.
  const tool_state = '{"id":9007199254740993,"nested":[-9007199254740993,9007199254740991,-9007199254740991,0.25,1e3,"42"]}';
  const bytes = parquetFixture([{ tool_state }], { version: 1, columns: { tool_state: [[]] } });
  const rows = await readParquet(arrayBuffer(bytes));
  expect(JSON.parse(JSON.stringify(rows))).toEqual([{
    tool_state: { id: "9007199254740993", nested: ["-9007199254740993", 9007199254740991, -9007199254740991, 0.25, 1000, "42"] },
  }]);
});

it("decodes schema-annotated nested list fields while retaining typed sibling fields", async () => {
  const rows = [{ tool_state: { records: [{ id: "a", payload: '{"x":[1,"1",null]}' }, { id: "b", payload: null }] } }];
  const bytes = parquetFixture(rows, { version: 1, columns: { tool_state: [["records", null, "payload"]] } });
  expect(await readParquet(arrayBuffer(bytes))).toEqual([{ tool_state: { records: [{ id: "a", payload: { x: [1, "1", null] } }, { id: "b", payload: null }] } }]);
});

it("restores verifier and tool-state objects through DD metadata", async () => {
  const row = demo()[0];
  row.tool_state = { server: { mixed: [1, "1", null], records: [{ a: 1 }, { b: null }] } };
  row.verifier!.steps[0].oracle = { calls: [
    { server: "music", tool: "music-search-tracks", arguments: { query: "1989" } },
    { server: "music", tool: "music-search-tracks", arguments: { genre: "jazz" } },
  ] };
  const columns = { tool_state: [[]], verifier: [[]] };
  const restored = await readParquet(arrayBuffer(parquetFixture([row], { version: 1, columns }, true)));
  expect(restored).toEqual([row]);
  expect(JSON.parse(JSON.stringify(restored))).toEqual([row]);
  expect(finalDataset(restored)).toBe(true);
});


it.each([
  { version: 2, columns: { tool_state: [[]] } },
  { version: 1, columns: { tool_state: [[42]] } },
  { version: 1, columns: { tool_state: [[], []] } },
  { version: 1, columns: { missing: [[]] } },
])("rejects unsupported or malformed DD metadata instead of guessing: %j", async (plan) => {
  await expect(readParquet(arrayBuffer(parquetFixture([{ tool_state: "{}" }], plan)))).rejects.toThrow();
});

it("rejects malformed encoded JSON and wrong leaf types", async () => {
  for (const tool_state of ["{broken", 42])
    await expect(readParquet(arrayBuffer(parquetFixture([{ tool_state }], { version: 1, columns: { tool_state: [[]] } })))).rejects.toThrow("column 'tool_state'");
});

it("validates metadata in null-only and empty batches", async () => {
  const plan = { version: 1, columns: { payload: [[]] } };
  expect(await readParquet(arrayBuffer(parquetFixture([{ payload: null }], plan, true)))).toEqual([{ payload: null }]);
  await expect(readParquet(arrayBuffer(parquetFixture([{ payload: null }], plan)))).rejects.toThrow("column 'payload'");
  await expect(readParquet(arrayBuffer(parquetFixture([], plan)))).rejects.toThrow("column 'payload'");
});

it("distinguishes final datasets from partial, empty, and rejected rows without dropping any rows", () => {
  expect(finalDataset(demo())).toBe(true);
  expect(finalDataset({ rows: demo(), provenance: "kept" })).toBe(true);
  for (const data of [
    [],
    [{ scenario_description: "Scenario only" }],
    [...demo(), { blueprint: {} }],
    demo().map((r) => ({ ...r, candidate_rejection_stage: "task-gate" })),
  ])
    expect(finalDataset(data)).toBe(false);
  expect(records({ rows: [], metadata: {} })).toEqual([]);
  expect(() => records([null])).toThrow("Expected");
});
it("uses recorded metrics and durations, including zero input and the legacy yield summary", () => {
  const modern = yieldRows({
    "metrics.json": {
      yield_metrics: {
        stages: [
          { stage: "scenario", input_count: 0, forwarded_count: 0, rejected_count: 0, yield_rate: null },
        ],
      },
      duration_metrics: { stages: [{ stage: "scenario", duration_sec: 3 }] },
    },
  });
  expect(modern[0]).toEqual({
    stage: "scenario",
    input: 0,
    forwarded: 0,
    rejected: 0,
    rate: null,
    duration: 3,
  });
  expect(percent(modern[0].rate)).toBe("—");
  expect(percent(0)).toBe("0.0%");
  expect(percent(0.5)).toBe("50.0%");
  expect(
    yieldRows({
      "yield-summary.json": {
        stages: [{ stage: "task", input: 10, forwarded: 2, rejected: 8, yield_rate: 0.2 }],
      },
    })[0].rejected,
  ).toBe(8);
  expect(yieldRows({})).toEqual([]);
});
it("preserves large Parquet integers exactly while normalizing safe integers for JSON", () => {
  expect(jsonValues({ nested: [12n, 9007199254740993n] })).toEqual({ nested: [12, "9007199254740993"] });
});

it("distinguishes recorded outcomes from intermediate rows and identifies the rejecting stage", () => {
  const row = { input_id: "a", scenario_description: "Generated scenario" };
  expect(inspectRows([row], "stage-2-scenario-gate/filter/rejected.parquet")[0]).toMatchObject({
    outcome: "rejected",
    stage: "scenario-gate",
    row,
  });
  expect(inspectRows([row], "stage-2-scenario-gate/filter/accepted.parquet")[0].outcome).toBe("successful");
  expect(inspectRows(demo())[0].outcome).toBe("successful");
  expect(inspectRows(demo(), "stage-5-task-generation/parquet-files/batch.parquet")[0].outcome).toBe(
    "pending",
  );
  expect(inspectRows([{ ...row, candidate_rejection_stage: "custom-gate" }])[0]).toMatchObject({
    outcome: "rejected",
    stage: "custom-gate",
  });
});

it("loads final outcomes without duplicating earlier stage snapshots, and handles unfinished runs", () => {
  const paths = [
    "dataset/batch.parquet",
    "stage-2-scenario-gate/filter/rejected.parquet",
    "stage-2-scenario-gate/filter/accepted.parquet",
    "stage-2-scenario-gate/parquet-files/batch.parquet",
    "stage-10-task-gate/filter/rejected.parquet",
    "stage-10-task-gate/filter/accepted.parquet",
    "stage-10-task-gate/parquet-files/batch.parquet",
  ];
  const generation: Generation = {
    label: "run",
    artifacts: paths.map((path) => ({ path, kind: "rows" })),
    metadata: {},
    warnings: [],
  };
  expect(outcomeSources(generation, true)).toEqual([paths[1], paths[4]]);
  expect(outcomeSources(generation, false)).toEqual([paths[5], paths[1], paths[4]]);
  generation.artifacts = [{ path: paths[3], kind: "rows" }];
  expect(outcomeSources(generation, false)).toEqual([paths[3]]);
});

it("reads rejection scores and explanations stored as either JSON text or structured data", () => {
  const criteria = [{ name: "memory_dependency", score: 0, min_score: 1, explanation: "No reusable fact" }];
  expect(rejectionCriteria({ candidate_rejection_criteria: JSON.stringify(criteria) })).toEqual(criteria);
  expect(rejectionCriteria({ candidate_rejection_criteria: criteria })).toEqual(criteria);
  expect(rejectionCriteria({ candidate_rejection_criteria: "broken JSON" })).toEqual([]);
});

it("marks the rejected content red while keeping earlier accepted content green", () => {
  const row = {
    scenario_description: "Scenario",
    blueprint: { title: "Blueprint" },
    dataset_task: { title: "Task" },
    candidate_rejection_stage: "task-semantic-gate",
    candidate_rejection_reason: "Leaked dependency",
  };
  const entry = inspectRows([row])[0];
  expect(contentStatus(entry, "scenario_description")).toBe("Accepted");
  expect(contentStatus(entry, "blueprint")).toBe("Accepted");
  expect(contentStatus(entry, "dataset_task")).toBe("Rejected");
  expect(contentStatus(inspectRows(demo())[0], "verifier")).toBe("Accepted");
});

it("keeps unassessed output neutral and uses rejection criteria and validation evidence", () => {
  const entry = inspectRows([{ scenario_description: "Still generating" }])[0];
  expect(contentStatus(entry, "scenario_description")).toBe("Not assessed");
  const accepted = inspectRows([entry.row], "stage-2-scenario-gate/filter/accepted.parquet")[0];
  expect(contentStatus(accepted, "scenario_description")).toBe("Accepted");
  const rejected = inspectRows([
    {
      ...entry.row,
      blueprint: {},
      candidate_rejection_stage: "custom-gate",
      candidate_rejection_reason: "Invalid blueprint",
      candidate_rejection_criteria: [{ column: "task_blueprint_validation.is_valid" }],
    },
  ])[0];
  expect(contentStatus(rejected, "blueprint")).toBe("Rejected");
  expect(contentStatus(rejected, "scenario_description")).toBe("Accepted");
  const invalid = inspectRows([{ blueprint: {}, task_blueprint_validation: { is_valid: false } }])[0];
  expect(contentStatus(invalid, "blueprint")).toBe("Rejected");
});

it("parses quality_metrics gates, overall durations, and attempt_metrics without recorded_count", () => {
  const metadata = {
    "metrics.json": {
      duration_metrics: {
        overall: { active_sec: 12.5, reused_sec: 4.0, total_sec: 16.5 },
        stages: [{ stage: "scenario-generation", duration_sec: 5.0, execution: "active" }],
      },
      quality_metrics: {
        gates: [
          {
            gate: "scenario-generation",
            accepted_count: 8,
            rejected_count: 2,
            evaluated_count: 10,
            criteria: [
              {
                criterion: "broad_user_goal",
                passed_count: 8,
                failed_count: 2,
                invalid_count: 0,
                evaluated_count: 10,
                average_score: 0.8,
              },
            ],
          },
        ],
      },
      attempt_metrics: {
        columns: [
          {
            stage: "scenario-generation",
            column: "scenario_description",
            row_count: 10,
            total_attempts: 14,
            average_attempts: 1.4,
          },
        ],
      },
    },
  };

  expect(durationSummary(metadata)).toEqual({ active_sec: 12.5, reused_sec: 4.0, total_sec: 16.5 });
  const gates = qualityGateMetrics(metadata);
  expect(gates).toHaveLength(1);
  expect(gates[0].criteria[0]).toMatchObject({
    criterion: "broad_user_goal",
    passed_count: 8,
    failed_count: 2,
    average_score: 0.8,
  });
  const attempts = attemptRows(metadata, []);
  expect(attempts.fromMetrics).toBe(true);
  expect(attempts.rows[0]).toMatchObject({
    column: "scenario_description",
    row_count: 10,
    recorded_count: 10,
    average_attempts: 1.4,
  });
});
