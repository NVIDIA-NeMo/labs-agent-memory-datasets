/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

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

test("Pages build loads at a subpath and inspects JSON datasets without any backend calls", async ({
  page,
}) => {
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
  await page.getByRole("button", { name: "Overview", exact: true }).click();
  await expect(page.getByRole("main", { name: "Dataset overview" })).toBeVisible();
  expect(requests.filter((url) => new URL(url).pathname.includes("/api/"))).toEqual([]);
  expect(errors).toEqual([]);
});

test("inspects partial JSON with traces without requiring a task schema", async ({ page }) => {
  await page.addInitScript(() =>
    Object.defineProperty(window, "showOpenFilePicker", { value: undefined, configurable: true }),
  );
  await page.goto("./");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "scenario.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify([
        {
          input_id: "candidate-17",
          scenario_description: "Remember the postponed launch",
          scenario_description__attempts: 3,
          scenario_description__trace: [
            { role: "assistant", content: [{ type: "text", text: "Retained generation response" }] },
          ],
          candidate_rejection_reason: "Missing cross-session dependency",
        },
      ]),
    ),
  });
  await expect(page.getByText("Missing cross-session dependency", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "View traces (1)", exact: true }).click();
  const drawer = page.getByRole("complementary", { name: "Generation traces and reasoning" });
  await expect(drawer.getByText("Retained generation response", { exact: true })).toBeVisible();
  await expect(drawer.getByText("scenario_description__trace", { exact: true })).toBeVisible();
  await expect(drawer.getByText("3 attempts", { exact: true })).toBeVisible();
});

test("imports nested Parquet in the hosted build and inspects initial state and verifier oracles", async ({
  page,
}) => {
  const { parquetFixture } = await import("../testParquet");
  const rows = demo();
  rows[0].dataset_task.title = "Parquet Atlas";
  rows[0].tool_state = {
    server: {
      records: [{ a: 1 }, { b: null }],
      mixed: [1, "1", false, null],
      text: ["42", "null", '{"x":1}'],
    },
  };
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
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "batch.parquet",
    mimeType: "application/octet-stream",
    buffer: parquetFixture(rows, { version: 1, columns: { tool_state: [[]], verifier: [[]] } }, true),
  });
  await expect(page.getByRole("heading", { name: "Parquet Atlas" })).toBeVisible();
  const detail = page.locator(".storyboard-detail");
  await detail.getByText(/Oracle reference solution/).click();
  await expect(detail.getByText("music.music-search-tracks")).toHaveCount(2);
  await page.getByRole("tab", { name: /^Initial State/ }).click();
  await expect(page.getByRole("table", { name: "server records" })).toBeVisible();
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
  await expect(page.getByRole("main", { name: "Dataset overview" })).toBeVisible();
  await expect(page.getByText("50.0% yield")).toBeVisible();
  await page.getByRole("button", { name: /^Tasks/ }).click();
  await page.getByText("Discarded (1)", { exact: true }).click();
  await page.getByRole("table", { name: "Dataset tasks" }).locator("tbody tr").first().click();
  await expect(page.getByRole("heading", { name: "Rejected folder candidate", exact: true })).toBeVisible();
  await expect(
    page.getByRole("main", { name: "Task detail" }).getByText("Missing memory dependency", { exact: true }),
  ).toBeVisible();
});
