/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";
import { demo } from "../src/demo";
import { editInspector } from "./inspector";
import { selectNativeDataset } from "./nativePicker";

// Run the same user workflows against the dev server and the production build.
export function browserWorkflowTests() {
  test("enables abandoning only for changed dataset values or unapplied form edits", async ({ page }) => {
    await page.goto("./");
    const toolbar = page.getByRole("toolbar", { name: "Dataset actions", exact: true });
    const abandon = toolbar.getByRole("button", { name: "Abandon all changes", exact: true });
    await expect(abandon).toBeDisabled();
    await editInspector(page);
    const instruction = page.getByLabel("Instruction", { exact: true });
    const initialInstruction = await instruction.inputValue();
    await instruction.fill(initialInstruction + " Revised.");
    await expect(abandon).toBeEnabled();
    await toolbar.getByRole("button", { name: "Undo", exact: true }).click();
    await expect(instruction).toHaveValue(initialInstruction);
    await expect(abandon).toBeDisabled();
    const checks = page.getByLabel("Checks JSON", { exact: true });
    const initialChecks = await checks.inputValue();
    await checks.fill("[]");
    await expect(abandon).toBeEnabled();
    await expect(toolbar.getByRole("button", { name: "Save dataset", exact: true })).toBeDisabled();
    await checks.fill(initialChecks);
    await expect(abandon).toBeDisabled();
    await checks.fill("[]");
    await page.getByRole("button", { name: "Read view", exact: true }).click();
    await expect(abandon).toBeEnabled();
    await abandon.click();
    await page.getByRole("dialog", { name: "Abandon all changes?", exact: true }).getByRole("button", { name: "Abandon all changes", exact: true }).click();
    await expect(abandon).toBeDisabled();
    await editInspector(page);
    await expect(checks).toHaveValue(initialChecks);
  });

  test("saves with browser file APIs and keeps unsaved status at the top of the dataset view", async ({ page }, info) => {
    const file = info.outputPath("browser-save.json");
    const original = { rows: demo(), metadata: { keep: "source metadata" } };
    await fs.mkdir(path.dirname(file), { recursive: true });
    await fs.writeFile(file, JSON.stringify(original));
    const backendWrites: string[] = [];
    page.on("request", (request) => {
      if (/\/api\/(save|validate|open)(?:$|\?)/.test(request.url())) backendWrites.push(request.url());
    });
    await page.route("**/api/capabilities", (route) => route.fulfill({ status: 404, json: {} }));
    await page.goto("./");
    await page.getByRole("button", { name: "Open dataset", exact: true }).click();
    await selectNativeDataset(page, file);
    await editInspector(page);
    await page.getByLabel("Instruction", { exact: true }).fill("Save this browser-only change.");
    const toolbar = page.getByRole("toolbar", { name: "Dataset actions", exact: true });
    const unsaved = toolbar.getByRole("status");
    await expect(unsaved).toHaveText("Unsaved edits");
    await page.getByRole("button", { name: "Hide Inspector", exact: true }).click();
    await expect(unsaved).toBeVisible();
    await page.getByRole("tab", { name: "Task environment", exact: true }).click();
    await expect(unsaved).toBeVisible();
    await page.getByRole("tab", { name: "Generation Pipeline Details", exact: true }).click();
    await expect(unsaved).toBeHidden();
    await page.getByRole("tab", { name: "View & Edit Dataset", exact: true }).click();
    await expect(unsaved).toBeVisible();
    await toolbar.getByRole("button", { name: "Save dataset", exact: true }).click();
    await expect(toolbar.getByText("Saved", { exact: true })).toBeVisible();
    await expect(toolbar.getByRole("button", { name: "Abandon all changes", exact: true })).toBeDisabled();
    const saved = JSON.parse(await fs.readFile(file, "utf8"));
    expect(saved.rows[0].dataset_task.steps[0].workload.user_turns).toEqual(["Save this browser-only change."]);
    expect(saved.metadata).toEqual(original.metadata);
    expect(saved.rows[0].verifier).toEqual(original.rows[0].verifier);
    expect(backendWrites).toEqual([]);
    await expect(unsaved).toBeHidden();
  });

  test("enables drafting from backend capabilities and uses the configured drafting service", async ({ page }) => {
    await page.route("**/api/capabilities", (route) => route.fulfill({ json: { llm: true } }));
    await page.route("**/api/catalog", (route) => route.fulfill({ json: { servers: [], llm: false } }));
    await page.route("**/api/draft", (route) => route.fulfill({ json: {
      name: "Review the browser workflow", instruction: "Review the earlier decision.",
      summary: "Review the established decision.", key_details: ["Recall the owner"],
      checks: demo()[0].verifier!.steps[0].checks,
    } }));
    await page.goto("./");
    await page.getByRole("button", { name: "+ Add step", exact: true }).click();
    await page.getByRole("textbox", { name: "Facts this step recalls" }).fill("Maya");
    await page.getByRole("option", { name: "Maya is the Atlas launch owner." }).click();
    await page.getByLabel("New step instruction").fill("Review the earlier decision.");
    const draft = page.getByRole("button", { name: "Help draft metadata with LLM", exact: true });
    await expect(draft).toBeEnabled();
    await draft.click();
    await expect(page.getByLabel("New step name")).toHaveValue("Review the browser workflow");
  });

  test("keeps manual authoring available when the drafting backend is unavailable", async ({ page }) => {
    await page.route("**/api/capabilities", (route) => route.fulfill({ status: 404, body: "No backend" }));
    await page.goto("./");
    await page.getByRole("button", { name: "+ Add step", exact: true }).click();
    await page.getByRole("textbox", { name: "Facts this step recalls" }).fill("Maya");
    await page.getByRole("option", { name: "Maya is the Atlas launch owner." }).click();
    await page.getByLabel("New step instruction").fill("Review the earlier decision.");
    await expect(page.getByText("LLM drafting is unavailable because no configured backend could be reached.", { exact: false })).toBeVisible();
    await expect(page.getByRole("button", { name: "Help draft metadata with LLM", exact: true })).toBeDisabled();
    await page.getByLabel("New step name").fill("Manually authored step");
    await expect(page.getByLabel("New step name")).toHaveValue("Manually authored step");
  });
}
