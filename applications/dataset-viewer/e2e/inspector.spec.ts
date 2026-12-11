/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
import { demo } from "../src/demo";
import { editInspector } from "./inspector";

test("reads runtime inputs, explicitly edits, and preserves edits when collapsing or switching views", async ({ page }) => {
  const row = demo()[0];
  const step = row.dataset_task.steps[0];
  step.workload.user_turns = ["Confirm **Thursday**.\n\n- Contact Maya\n- Use `atlas.md`"];
  const verifier = row.verifier!.steps.find((item) => item.step_id === step.step_id)!;
  verifier.memory_probes[0].description = "Runtime memory expectation from the verifier.";
  verifier.oracle = {
    calls: [{ server: "fake-documents", tool: "get_document", arguments_json: '{"document_id":"atlas"}' }],
    response: "Reviewed **Atlas**.",
  };
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "reading.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify([row])),
  });
  const inspector = page.getByRole("complementary", { name: "Inspector", exact: true });
  await expect(inspector.getByRole("heading", { name: step.name })).toBeVisible();
  await expect(inspector.locator("strong", { hasText: "Thursday" })).toBeVisible();
  await expect(inspector.getByRole("listitem")).toHaveCount(2);
  await expect(inspector.getByText("Runtime memory expectation from the verifier.")).toBeVisible();
  await expect(inspector.getByRole("textbox")).toHaveCount(0);
  await inspector.getByText("1. fake-documents.get_document", { exact: true }).click();
  await expect(inspector.getByText('"document_id": "atlas"', { exact: false })).toBeVisible();
  await editInspector(page);
  await inspector.getByLabel("Instruction", { exact: true }).fill("Confirm **Friday**.");
  await inspector.getByLabel("Checks JSON", { exact: true }).fill("[]");
  await inspector.getByRole("button", { name: "Read view", exact: true }).click();
  await expect(inspector.locator("strong", { hasText: "Friday" })).toBeVisible();
  await expect(page.getByRole("toolbar", { name: "Dataset actions" }).getByRole("status")).toHaveText("Unsaved edits");
  await expect(inspector.getByRole("status").filter({ hasText: "Checks have unapplied edits" })).toBeVisible();
  const graph = page.locator(".react-flow");
  const originalWidth = (await graph.boundingBox())!.width;
  await inspector.getByRole("button", { name: "Hide Inspector", exact: true }).click();
  await expect.poll(async () => (await graph.boundingBox())!.width).toBeGreaterThan(originalWidth + 200);
  await inspector.getByRole("button", { name: "Show Inspector", exact: true }).click();
  await editInspector(page);
  await expect(inspector.getByLabel("Checks JSON", { exact: true })).toHaveValue("[]");
  await page.getByRole("tab", { name: "Generation Pipeline Details", exact: true }).click();
  await page.getByRole("tab", { name: "View & Edit Dataset", exact: true }).click();
  await expect(inspector.getByLabel("Instruction", { exact: true })).toHaveValue("Confirm **Friday**.");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON", exact: true }).click();
  const saved = JSON.parse(await fs.readFile((await (await download).path())!, "utf8"))[0];
  expect(saved.dataset_task.steps[0].workload.user_turns).toEqual(["Confirm **Friday**."]);
  expect(saved.blueprint).toEqual(row.blueprint);
  expect(saved.verifier).toEqual(row.verifier);
});

test("selecting a fact shows its text once, its establishing step, and its recall steps", async ({ page }) => {
  const row = demo()[0];
  const dependency = row.blueprint.dependencies[0];
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "probes.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify([row])),
  });
  await page.locator(`[data-id="fact:${dependency.dependency_id}"]`).click();
  const inspector = page.getByRole("complementary", { name: "Inspector", exact: true });
  await expect(inspector.getByText(dependency.fact, { exact: true })).toHaveCount(1);
  await expect(inspector.getByRole("region", { name: "Established in", exact: true })).toContainText("Step 1 · Establish the release decision");
  const recalled = inspector.getByRole("region", { name: "Recalled in", exact: true });
  await expect(recalled.getByRole("listitem")).toHaveText(["Step 2 · Prepare the rollout", "Step 3 · Write the customer update"]);
  await inspector.getByRole("button", { name: "Step 1 · Establish the release decision", exact: true }).click();
  await expect(inspector.getByRole("heading", { name: "Establish the release decision", exact: true })).toBeVisible();
  await expect(page.locator('[data-id="step:step-1"]')).toHaveClass(/selected/);
  await expect(page.locator('.step-item.active')).toContainText("Establish the release decision");
  await page.locator(`[data-id="fact:${dependency.dependency_id}"]`).click();
  await inspector.getByRole("button", { name: "Step 2 · Prepare the rollout", exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(inspector.getByRole("heading", { name: "Prepare the rollout", exact: true })).toBeVisible();
  await expect(page.locator('[data-id="step:step-2"]')).toHaveClass(/selected/);
  await expect(page.locator('.step-item.active')).toContainText("Prepare the rollout");
  await page.locator(`[data-id="fact:${dependency.dependency_id}"]`).click();
  await expect(inspector.getByRole("textbox")).toHaveCount(0);
  await editInspector(page);
  await inspector.getByLabel("3. Write the customer update", { exact: true }).uncheck();
  await inspector.getByRole("button", { name: "Read view", exact: true }).click();
  await expect(recalled.getByRole("listitem")).toHaveText(["Step 2 · Prepare the rollout"]);
});

test("completion checks and memory probes present the same content and styling in both views", async ({ page }) => {
  const row = demo()[0];
  row.verifier!.steps[0].checks[1] = {
    check_id: "permission", type: "tool_state", category: "memory_application",
    description: "Document remains **read-only**.", server: "fake-documents",
    query: "SELECT role FROM permissions", role: "invariant", weight: 2,
  };
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "shared-details.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify([row])),
  });
  const inspector = page.getByRole("complementary", { name: "Inspector", exact: true });
  await expect(inspector.getByText("Document remains", { exact: false })).toBeVisible();
  await expect(inspector.getByText("State query", { exact: true })).toBeHidden();
  for (const toggle of await inspector.getByText("Verification details", { exact: true }).all()) await toggle.click();
  await expect(inspector.getByText("State query", { exact: true })).toBeVisible();
  const settings = inspector.locator('.completion-check').nth(1).locator('dl');
  await expect(settings).toContainText("Verification method");
  await expect(settings).toContainText("Tool state");
  await expect(settings).toContainText("Scoring group");
  await expect(settings).toContainText("Memory application");
  await expect(settings).toContainText("Requirement");
  await expect(settings).toContainText("Invariant");
  await expect(inspector.getByText("Expected response detail", { exact: true })).toBeVisible();
  const presentation = async (selector: string) => page.locator(selector).evaluateAll((cards) => cards.map((card) => {
    const style = getComputedStyle(card);
    return {
      text: (card.textContent ?? "").replace(/\s+/g, " ").trim(),
      fontSize: style.fontSize, lineHeight: style.lineHeight,
      padding: style.padding, border: style.borderColor,
      badges: Array.from(card.querySelectorAll('.mantine-Badge-root')).map((badge) => {
        const style = getComputedStyle(badge);
        return { color: style.color, background: style.backgroundColor };
      }),
    };
  }));
  const checks = await presentation('.inspector .completion-check');
  const probes = await presentation('.inspector .memory-probe');
  expect(checks).toHaveLength(2);
  expect(probes).toHaveLength(2);
  await page.getByRole("tab", { name: "Generation Pipeline Details", exact: true }).click();
  await page.getByRole("tab", { name: /^Verifier —/ }).click();
  const details = page.getByRole("region", { name: "Verifier step details", exact: true });
  await expect(details.getByText("State query", { exact: true })).toBeHidden();
  for (const toggle of await details.getByText("Verification details", { exact: true }).all()) await toggle.click();
  await expect(details.getByText("State query", { exact: true })).toBeVisible();
  expect(await presentation('.verifier-layout .completion-check')).toEqual(checks);
  expect(await presentation('.verifier-layout .memory-probe')).toEqual(probes);
  await page.getByRole("button", { name: "Step 2 · Prepare the rollout", exact: true }).click();
  await expect(details.getByText("Recall this fact", { exact: true })).toHaveCount(2);
  const recallProbes = await presentation('.verifier-layout .memory-probe');
  await page.getByRole("tab", { name: "View & Edit Dataset", exact: true }).click();
  await page.locator('.step-select').nth(1).click();
  await expect(inspector.getByRole("heading", { name: "Prepare the rollout", exact: true })).toBeVisible();
  expect(await presentation('.inspector .memory-probe')).toEqual(recallProbes);
});
