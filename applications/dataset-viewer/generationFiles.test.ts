/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, expect, it } from "vitest";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { GenerationFiles } from "./generationFiles";
import { parquetFixture } from "./testParquet";
import { demo } from "./src/demo";

const dirs: string[] = [];
afterEach(async () => {
  for (const dir of dirs.splice(0)) await fs.rm(dir, { recursive: true, force: true });
});
async function setup() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "generation-files-"));
  dirs.push(root);
  return { root, files: new GenerationFiles(root) };
}
it("loads all published Parquet batches in order, with metadata and lazy rejection evidence", async () => {
  const { root, files } = await setup();
  await fs.mkdir(path.join(root, "dataset"));
  await fs.mkdir(path.join(root, "stage-2-gate/filter"), { recursive: true });
  const first = demo();
  const second = demo();
  second[0].dataset_task.title = "Second batch";
  await fs.writeFile(path.join(root, "dataset/b.parquet"), parquetFixture(second));
  await fs.writeFile(path.join(root, "dataset/a.parquet"), parquetFixture(first));
  await fs.writeFile(
    path.join(root, "metrics.json"),
    JSON.stringify({ yield_metrics: { overall: { yield_rate: 0.5 } } }),
  );
  await fs.writeFile(
    path.join(root, "stage-2-gate/filter/rejected.parquet"),
    parquetFixture([
      { scenario_description: "Failed scenario", candidate_rejection_reason: "No memory dependency" },
    ]),
  );
  const source = await files.open(root);
  expect(source.data).toEqual([...first, ...second]);
  expect(source.generation.metadata["metrics.json"]).toEqual({
    yield_metrics: { overall: { yield_rate: 0.5 } },
  });
  const rejected = await files.artifact(source.generation.id!, "stage-2-gate/filter/rejected.parquet");
  expect(rejected.data).toEqual([
    { scenario_description: "Failed scenario", candidate_rejection_reason: "No memory dependency" },
  ]);
});
it("opens incomplete runs without a published dataset, exposes filter summaries, and reports corrupt metadata", async () => {
  const { root, files } = await setup();
  await fs.mkdir(path.join(root, "stage-1-scenario/filter"), { recursive: true });
  await fs.writeFile(path.join(root, "metrics.json"), "invalid");
  await fs.writeFile(path.join(root, "stage-1-scenario/filter/summary.json"), '{"rejected_count":2}');
  const source = await files.open(root);
  expect(source.data).toEqual([]);
  expect(source.generation.warnings[0]).toContain("metrics.json");
  expect(await files.artifact(source.generation.id!, "stage-1-scenario/filter/summary.json")).toEqual({
    kind: "metadata",
    data: { rejected_count: 2 },
  });
});
it("enforces workspace and run boundaries, including symlink replacements and forged artifact paths", async () => {
  const { root, files } = await setup();
  const run = path.join(root, "run");
  await fs.mkdir(run);
  const outer = path.join(root, "outside.json");
  await fs.writeFile(outer, "[]");
  await expect(new GenerationFiles(run).open(outer)).rejects.toThrow("inside this workspace");
  const mounted = new GenerationFiles(run);
  await mounted.open(outer, true);
  expect((await mounted.open(outer)).data).toEqual([]);
  const file = path.join(run, "output.json");
  await fs.writeFile(file, "[]");
  const source = await files.open(run);
  await expect(files.artifact(source.generation.id!, "../outside.json")).rejects.toThrow("Reopen");
  await fs.unlink(file);
  await fs.symlink(outer, file);
  await expect(files.artifact(source.generation.id!, "output.json")).rejects.toThrow("outside");
});
it("keeps stage outputs out of the final editor and rejects ambiguous published formats", async () => {
  const { root, files } = await setup();
  await fs.mkdir(path.join(root, "stage-1-task"));
  await fs.writeFile(path.join(root, "stage-1-task/output.json"), JSON.stringify(demo()));
  expect((await files.open(path.join(root, "stage-1-task/output.json"))).generationOnly).toBe(true);
  await fs.mkdir(path.join(root, "dataset"));
  await fs.writeFile(path.join(root, "dataset/output.json"), "[]");
  await fs.writeFile(path.join(root, "dataset/a.parquet"), Buffer.from("invalid"));
  await expect(files.open(root)).rejects.toThrow("both JSON and Parquet");
});
it("treats standalone report.json as a dataset file while discovering evidence candidate reports as metadata", async () => {
  const { root, files } = await setup();
  const rows = demo();
  const standalone = path.join(root, "report.json");
  await fs.writeFile(standalone, JSON.stringify(rows));
  const openedStandalone = await files.open(standalone, true);
  expect(openedStandalone.data).toEqual(rows);
  expect(openedStandalone.generation.artifacts).toEqual([{ path: "report.json", kind: "rows" }]);

  const run = path.join(root, "run");
  await fs.mkdir(path.join(run, "evidence/candidate-abc"), { recursive: true });
  await fs.mkdir(path.join(run, "dataset"), { recursive: true });
  await fs.writeFile(path.join(run, "dataset/output.json"), JSON.stringify(rows));
  await fs.writeFile(
    path.join(run, "evidence/candidate-abc/report.json"),
    JSON.stringify({ status: "accepted", steps: [] }),
  );
  const openedRun = await files.open(run);
  expect(openedRun.data).toEqual(rows);
  expect(
    openedRun.generation.artifacts.find((a) => a.path === "evidence/candidate-abc/report.json"),
  ).toEqual({ path: "evidence/candidate-abc/report.json", kind: "metadata" });
  expect(await files.artifact(openedRun.generation.id!, "evidence/candidate-abc/report.json")).toEqual({
    kind: "metadata",
    data: { status: "accepted", steps: [] },
  });
});
