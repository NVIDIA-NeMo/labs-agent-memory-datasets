/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { importRunFolder } from "./runFolder";
import { demo } from "./demo";

function file(path: string, content: unknown): File {
  return Object.defineProperty(
    new File([JSON.stringify(content)], path.split("/").at(-1)!),
    "webkitRelativePath",
    { value: path },
  );
}

it("loads published rows and run metrics while keeping selected stage artifacts available on demand", async () => {
  const rows = demo();
  const source = await importRunFolder([
    file("run/dataset/output.json", rows),
    file("run/metrics.json", { yield_metrics: { overall: { input_count: 2, forwarded_count: 1 } } }),
    file("run/stage-2-gate/filter/summary.json", { rejected_count: 1 }),
    file("run/.private/metadata.json", { ignored: true }),
    file("run/unrelated/config.json", { ignored: true }),
  ]);
  expect(source.data).toEqual(rows);
  expect(source.generation.label).toBe("run");
  expect(source.generation.artifacts.map((item) => item.path)).toEqual([
    "dataset/output.json",
    "metrics.json",
    "stage-2-gate/filter/summary.json",
  ]);
  expect(source.generation.metadata["metrics.json"]).toMatchObject({
    yield_metrics: { overall: { input_count: 2 } },
  });
  expect(await source.artifact!("stage-2-gate/filter/summary.json")).toEqual({
    kind: "metadata",
    data: { rejected_count: 1 },
  });
  await expect(source.artifact!("../outside.json")).rejects.toThrow("not in the selected folder");
});

it("supports partial runs, reports malformed metrics, and rejects ambiguous published formats", async () => {
  const malformed = Object.defineProperty(new File(["{"], "metrics.json"), "webkitRelativePath", {
    value: "run/metrics.json",
  });
  const source = await importRunFolder([malformed, file("run/stage-1-scenario/filter/summary.json", {})]);
  expect(source.data).toEqual([]);
  expect(source.generation.warnings[0]).toContain("Cannot read metrics.json");
  await expect(
    importRunFolder([file("run/dataset/output.json", demo()), file("run/dataset/batch.parquet", [])]),
  ).rejects.toThrow("both JSON and Parquet");
  await expect(importRunFolder([file("parent/arbitrary/log.json", {})])).rejects.toThrow(
    "Choose a run folder",
  );
});

it("discovers qualification candidate reports only under evidence/candidate-*/report.json", async () => {
  const rows = demo();
  const source = await importRunFolder([
    file("run/dataset/output.json", rows),
    file("run/report.json", rows),
    file("run/evidence/candidate-123/report.json", { status: "rejected", reason: "Oracle failed" }),
  ]);
  expect(source.generation.artifacts.map((a) => [a.path, a.kind])).toEqual([
    ["dataset/output.json", "rows"],
    ["evidence/candidate-123/report.json", "metadata"],
  ]);
});
