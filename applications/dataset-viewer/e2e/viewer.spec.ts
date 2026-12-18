/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { test, expect } from "@playwright/test";
import { demo } from "../src/demo";
import { addStep } from "../src/model";

test("renders the demo task graph, navigates Overview and Tasks, and filters multi-row datasets", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "The Atlas launch" })).toBeVisible();
  await expect(page.locator(".react-flow__node")).toHaveCount(7);

  // Switch between Overview and Tasks
  await page.getByRole("button", { name: "Overview", exact: true }).click();
  await expect(page.getByRole("main", { name: "Dataset overview" })).toBeVisible();
  await page.getByRole("button", { name: /^Tasks/ }).click();
  await expect(page.getByRole("table", { name: "Dataset tasks" })).toBeVisible();

  // Open a multi-row dataset, search, and navigate with keyboard shortcuts
  const first = demo()[0];
  first.dataset_task.title = "Atlas launch";
  const second = demo()[0];
  second.dataset_task.task_id = "example-orion";
  second.dataset_task.title = "Orion migration";
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "multi.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify([first, second])),
  });

  const tableRows = page.getByRole("table", { name: "Dataset tasks" }).locator("tbody tr");
  await expect(tableRows).toHaveCount(2);
  await page.getByRole("textbox", { name: "Search tasks" }).fill("Orion");
  await expect(tableRows).toHaveCount(1);
  await expect(tableRows.first()).toContainText("Orion migration");
  await page.getByRole("textbox", { name: "Search tasks" }).fill("");
  await expect(tableRows).toHaveCount(2);

  await tableRows.first().click();
  await expect(page.getByRole("heading", { name: "Atlas launch" })).toBeVisible();
  await page.keyboard.press("]");
  await expect(page.getByRole("heading", { name: "Orion migration" })).toBeVisible();
  await page.keyboard.press("[");
  await expect(page.getByRole("heading", { name: "Atlas launch" })).toBeVisible();
  expect(errors).toEqual([]);
});

for (const viewport of [
  { width: 1440, height: 800 },
  { width: 1000, height: 700 },
]) {
  test(`keeps the last step accessible in a long sequence at ${viewport.width}×${viewport.height}`, async ({
    page,
  }) => {
    await page.setViewportSize(viewport);
    let row = demo()[0];
    while (row.dataset_task.steps.length < 40) {
      const number = row.dataset_task.steps.length + 1;
      row = addStep(
        row,
        number - 1,
        {
          name: `Additional step ${number}`,
          instruction: `Instruction for step ${number}.`,
          summary: `Perform step ${number}.`,
          key_details: [],
          checks: demo()[0].verifier!.steps[0].checks,
        },
        ["dep-owner"],
      );
    }
    await page.goto("/");
    await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
      name: "long-generated-dataset-for-sidebar-scroll-.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify([row])),
    });
    const rail = page.locator(".storyboard-rail");
    const last = rail.locator(".step-select").last();
    await expect(rail.locator(".step-select")).toHaveCount(40);
    await last.scrollIntoViewIfNeeded();
    await last.click();
    await expect(page.locator(".storyboard-detail")).toContainText("Instruction for step 40.");
  });
}

test("switches datasets with different server schemas cleanly", async ({ page }) => {
  const first = demo()[0];
  first.dataset_task.title = "CRM dataset";
  first.tool_state = { crm: { contacts: [{ id: "c1", name: "Maya" }] } };

  const second = demo()[0];
  second.dataset_task.title = "Music dataset";
  second.tool_state = { music: { tracks: [{ id: "t1", title: "Blue in Green" }] } };

  await page.goto("/");
  const input = page.locator('input[type="file"]:not([webkitdirectory])');
  await input.setInputFiles({
    name: "crm.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify([first])),
  });
  await page.getByRole("tab", { name: /^Initial State/ }).click();
  await expect(page.getByRole("table", { name: "crm contacts" })).toContainText("Maya");

  await input.setInputFiles({
    name: "music.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify([second])),
  });
  await expect(page.getByRole("heading", { name: "Music dataset" })).toBeVisible();
  await page.getByRole("tab", { name: /^Initial State/ }).click();
  await expect(page.getByRole("table", { name: "music tracks" })).toContainText("Blue in Green");
});
