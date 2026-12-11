/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { browserWorkflowTests } from "./browserWorkflow";
import { editInspector } from "./inspector";
import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
import { demo } from "../src/demo";

test("Pages build serves the project license and bundled dependency notices", async ({ request }) => {
  const license = await request.get("./LICENSE");
  expect(license.ok()).toBe(true);
  expect(await license.body()).toEqual(await fs.readFile(new URL("../../../LICENSE", import.meta.url)));

  const notices = await request.get("./THIRD-PARTY-NOTICES.txt");
  expect(notices.ok()).toBe(true);
  const text = await notices.text();
  expect(text).toMatch(/^@mantine\/core@\S+ \(MIT\)$/m);
  expect(text).toMatch(/^tslib@\S+ \(0BSD\)\n\nCopyrightNotice\.txt/m);
  const sections = text.split(/\n-{72}\n/);
  const compressorNotices = sections.find((section) => /^hyparquet-compressors@\S+/m.test(section));
  expect(compressorNotices).toContain("Copyright 2015 Devon Govett, MIT License");
  expect(compressorNotices).toContain("Copyright 2013 Google Inc, Apache License 2.0");
  expect(compressorNotices).toContain("Copyright (c) 2023 Arjun Barrett");
  const parquetNotices = sections.find((section) => /^hyparquet@\S+/m.test(section));
  expect(parquetNotices).toContain("Copyright (c) 2016 Zhipeng Jia");
});

test("Pages build loads at a subpath and imports, edits, and exports without a backend", async ({ page }) => {
  const errors: string[] = [];
  const requests: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => requests.push(request.url()));
  await page.addInitScript(() =>
    Object.defineProperty(window, "showOpenFilePicker", { value: undefined, configurable: true }),
  );
  await page.goto("./");
  await expect(page).toHaveTitle("Memory · Dataset viewer");
  await expect(page.getByRole("heading", { name: "The Atlas launch" })).toBeVisible();
  await expect(page.locator(".react-flow__node")).toHaveCount(7);
  await expect(page.getByRole("button", { name: "Open dataset", exact: true })).toBeEnabled();

  const rows = demo();
  rows[0].dataset_task.title = "Imported dataset";
  const choosing = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await page.getByRole("menuitem", { name: "Open file…", exact: true }).click();
  await (
    await choosing
  ).setFiles({
    name: "dataset.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(rows)),
  });
  await expect(page.getByRole("heading", { name: "Imported dataset" })).toBeVisible();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Keep the agreed Thursday date.");
  await expect(page.getByRole("button", { name: "Save dataset", exact: true })).toBeEnabled();
  const downloaded = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON", exact: true }).click();
  const file = await (await downloaded).path();
  const exported = JSON.parse(await fs.readFile(file!, "utf8"));
  expect(exported[0].dataset_task.steps[0].workload.user_turns[0]).toBe("Keep the agreed Thursday date.");
  expect(requests.filter((url) => new URL(url).pathname.includes("/api/") && !new URL(url).pathname.endsWith("/api/capabilities"))).toEqual([]);
  expect(errors).toEqual([]);
});

test("inspects partial JSON without requiring a task schema or exposing the example editor", async ({
  page,
}) => {
  await page.addInitScript(() =>
    Object.defineProperty(window, "showOpenFilePicker", { value: undefined, configurable: true }),
  );
  await page.goto("./");
  await page
    .locator('input[type="file"]:not([webkitdirectory])')
    .setInputFiles({
      name: "scenario.json",
      mimeType: "application/json",
      buffer: Buffer.from(
        JSON.stringify([
          {
            input_id: "candidate-17",
            scenario_description: "Remember the postponed launch",
            scenario_description__attempts: 3,
            scenario_description__trace: [{ role: "assistant", content: [{ type: "text", text: "Retained generation response" }] }],
            candidate_rejection_reason: "Missing cross-session dependency",
          },
        ]),
      ),
    });
  await expect(page.getByRole("tab", { name: "Generation Pipeline Details", exact: true })).toHaveAttribute(
    "aria-selected",
    "true",
  );
  await expect(page.getByRole("tab", { name: "View & Edit Dataset", exact: true })).toBeDisabled();
  await expect(page.getByText("Missing cross-session dependency", { exact: true })).toBeVisible();
  await expect(page.getByText("Yield metrics are unavailable.", { exact: false })).toBeVisible();
  await expect(page.getByRole("button", { name: "Save dataset", exact: true })).toBeHidden();
  await expect(page.getByRole("button", { name: "Download JSON", exact: true })).toBeHidden();
  await page.getByRole("button", { name: "Scenario traces (1)" }).click();
  const traces = page.getByRole("dialog", { name: "Scenario traces", exact: true });
  await expect(traces.getByText("Retained generation response", { exact: true })).toBeVisible();
  await expect(traces.getByText("scenario_description__trace", { exact: true })).toBeVisible();
  await expect(traces.getByText("Column attempts (scenario_description): 3", { exact: true })).toBeVisible();
});

test("imports nested Parquet in the hosted build and preserves editor changes across views", async ({
  page,
}) => {
  const { parquetFixture } = await import("../testParquet");
  const rows = demo();
  rows[0].dataset_task.title = "Parquet Atlas";
  rows[0].tool_state = { server: { records: [{ a: 1 }, { b: null }], mixed: [1, "1", false, null], text: ["42", "null", '{"x":1}'] } };
  rows[0].verifier!.steps[0].oracle = {
    calls: [
      { server: "music", tool: "music-search-tracks", arguments: { query: "1989" } },
      { server: "music", tool: "music-search-tracks", arguments: { genre: "jazz" } },
    ],
    response: "Updated.",
  };
  await page.addInitScript(() =>
    Object.defineProperty(window, "showOpenFilePicker", { value: undefined, configurable: true }),
  );
  await page.goto("./");
  await page
    .locator('input[type="file"]:not([webkitdirectory])')
    .setInputFiles({
      name: "batch.parquet",
      mimeType: "application/octet-stream",
      buffer: parquetFixture(rows, { version: 1, columns: { tool_state: [[]], verifier: [[]] } }, true),
    });
  await expect(page.getByRole("heading", { name: "Parquet Atlas" })).toBeVisible();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Edited Parquet instruction.");
  await editInspector(page);
  await page.getByLabel("Checks JSON", { exact: true }).fill("[]");
  await page.getByRole("tab", { name: "Generation Pipeline Details", exact: true }).click();
  await expect(page.getByRole("main", { name: "Generation inspection" })).toBeVisible();
  await page.getByRole("tab", { name: "View & Edit Dataset", exact: true }).click();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue("Edited Parquet instruction.");
  await editInspector(page);
  await expect(page.getByLabel("Checks JSON", { exact: true })).toHaveValue("[]");
  const downloaded = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON", exact: true }).click();
  const exported = JSON.parse(await fs.readFile((await (await downloaded).path())!, "utf8"));
  const expected = structuredClone(rows);
  expected[0].dataset_task.steps[0].workload.user_turns = ["Edited Parquet instruction."];
  expect(exported).toEqual(expected);
});

test("opens a native run folder with yield metrics and rejected Parquet rows without a backend", async ({
  page,
}, info) => {
  const { parquetFixture } = await import("../testParquet");
  const root = info.outputPath("native-run");
  await fs.mkdir(`${root}/dataset`, { recursive: true });
  await fs.mkdir(`${root}/stage-2-gate/filter`, { recursive: true });
  await fs.writeFile(`${root}/dataset/batch.parquet`, parquetFixture(demo()));
  await fs.writeFile(
    `${root}/metrics.json`,
    JSON.stringify({
      yield_metrics: { overall: { input_count: 2, forwarded_count: 1, rejected_count: 1, yield_rate: 0.5 } },
    }),
  );
  await fs.writeFile(
    `${root}/stage-2-gate/filter/rejected.parquet`,
    parquetFixture([
      {
        scenario_description: "Rejected folder candidate",
        candidate_rejection_stage: "scenario-gate",
        candidate_rejection_reason: "Missing memory dependency",
      },
    ]),
  );
  await page.goto("./");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  const choosing = page.waitForEvent("filechooser");
  await page.getByRole("menuitem", { name: "Open run folder…", exact: true }).click();
  await (await choosing).setFiles(root);
  await expect(page.getByRole("heading", { name: "The Atlas launch", exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "Generation Pipeline Details", exact: true }).click();
  await expect(page.getByText("Overall yield: 50.0%", { exact: true })).toBeVisible();
  await page.getByText("Rejected (1)", { exact: true }).click();
  await expect(page.getByText("Rejected folder candidate", { exact: true })).toBeVisible();
  await expect(page.getByText("Missing memory dependency", { exact: true })).toBeVisible();
});

browserWorkflowTests();
