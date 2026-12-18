/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { test, expect } from "@playwright/test";
import { demo } from "../src/demo";

test("reads runtime inputs with progressive disclosure and blocks external markdown images", async ({
  page,
}) => {
  const externalRequests: string[] = [];
  page.on("request", (req) => {
    if (req.url().includes("example.invalid")) externalRequests.push(req.url());
  });
  const row = demo()[0];
  const step = row.dataset_task.steps[0];
  step.workload.user_turns = [
    "Confirm **Thursday**.\n\n- Contact Maya\n- Use `atlas.md`\n\n![Architecture diagram](https://example.invalid/pixel.png)",
  ];
  const verifier = row.verifier!.steps.find((item) => item.step_id === step.step_id)!;
  verifier.memory_probes[0].description = "Runtime memory expectation from the verifier.";
  verifier.oracle = {
    calls: [{ server: "fake-documents", tool: "get_document", arguments_json: '{"document_id":"atlas"}' }],
    response: "Reviewed **Atlas**.",
  };
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "reading.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify([row])),
  });
  const detail = page.locator(".storyboard-detail");
  await expect(detail.getByRole("heading", { name: step.name })).toBeVisible();
  await expect(detail.locator("strong", { hasText: "Thursday" })).toBeVisible();
  await expect(detail.getByRole("listitem")).toHaveCount(2);
  await expect(detail.getByRole("textbox")).toHaveCount(0);
  await expect(detail.locator("img")).toHaveCount(0);
  await expect(detail.getByText("[Image: Architecture diagram]")).toBeVisible();
  expect(externalRequests).toEqual([]);

  // Progressive disclosure: expand Memory probes and Oracle reference solution
  await detail.getByText(/Memory probes/).click();
  await expect(detail.getByText("Runtime memory expectation from the verifier.")).toBeVisible();
  await detail.getByText(/Oracle reference solution/).click();
  await expect(detail.getByText("fake-documents.get_document", { exact: true })).toBeVisible();
  await expect(detail.getByText("atlas", { exact: true })).toBeVisible();

  // Read-only viewer has no Edit mode switch or Save button
  await expect(page.getByRole("switch", { name: "Edit mode" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Save dataset" })).toHaveCount(0);
});

test("selecting a fact from the graph or keyboard-accessible dependency matrix navigates between steps", async ({
  page,
}) => {
  const row = demo()[0];
  const dependency = row.blueprint.dependencies[0];
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "probes.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify([row])),
  });
  await page.locator(`[data-id="fact:${dependency.dependency_id}"]`).click();
  const detail = page.locator(".storyboard-detail");
  await expect(detail.getByText(dependency.fact, { exact: true })).toHaveCount(1);
  await expect(detail.getByRole("region", { name: "Established in", exact: true })).toContainText(
    "Step 1 · Establish the release decision",
  );
  const recalled = detail.getByRole("region", { name: "Recalled in", exact: true });
  await expect(recalled).toContainText("Step 2 · Prepare the rollout");
  await expect(recalled).toContainText("Step 3 · Write the customer update");

  await detail.getByRole("button", { name: "Step 1 · Establish the release decision", exact: true }).click();
  await expect(detail.getByRole("heading", { name: "Establish the release decision", exact: true })).toBeVisible();
  await expect(page.locator('[data-id="step:step-1"]')).toHaveClass(/selected/);
  await expect(page.locator(".step-item.active")).toContainText("Establish the release decision");

  // Switch to Dependency matrix and activate a canonical memory fact via keyboard
  await page.getByText("Dependency matrix", { exact: true }).click();
  const matrixButton = page
    .getByRole("table", { name: "Memory dependency matrix" })
    .getByRole("button", { name: dependency.fact, exact: true });
  await matrixButton.focus();
  await page.keyboard.press("Enter");
  await expect(detail.getByRole("region", { name: "Established in", exact: true })).toBeVisible();
});

test("renders completion checks and memory probes with progressive disclosure in the step storyboard", async ({
  page,
}) => {
  const row = demo()[0];
  row.verifier!.steps[0].checks[1] = {
    check_id: "permission",
    type: "tool_state",
    category: "memory_application",
    description: "Document remains **read-only**.",
    server: "fake-documents",
    query: "SELECT role FROM permissions",
    role: "invariant",
    weight: 2,
  };
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "shared-details.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify([row])),
  });
  const detail = page.locator(".storyboard-detail");
  await expect(detail.getByText("Document remains", { exact: false })).toBeVisible();
  await expect(detail.getByText("State query", { exact: true })).toBeHidden();
  for (const toggle of await detail.getByText("Verification details", { exact: true }).all()) {
    await toggle.click();
  }
  await expect(detail.getByText("State query", { exact: true })).toBeVisible();
  const settings = detail.locator(".completion-check").nth(1).locator("dl");
  await expect(settings).toContainText("Verification method");
  await expect(settings).toContainText("Tool state");
  await expect(settings).toContainText("Scoring group");
  await expect(settings).toContainText("Memory application");
  await expect(settings).toContainText("Requirement");
  await expect(settings).toContainText("Invariant");
  await expect(detail.getByText("Expected response detail", { exact: true })).toBeVisible();

  await detail.getByText(/Memory probes/).click();
  await expect(detail.locator(".memory-probe")).toHaveCount(2);
  await page.locator(".step-select").nth(1).click();
  await expect(detail.getByRole("heading", { name: "Prepare the rollout", exact: true })).toBeVisible();
  await detail.getByText(/Memory probes/).click();
  await expect(detail.getByText("Recall this fact", { exact: true })).toHaveCount(2);
});

test("renders verifier-only rows and lets users switch to Overview & Steps on state-only discarded rows", async ({
  page,
}) => {
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "edge-rows.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify([
        {
          input_id: "verifier-only-1",
          verifier: {
            steps: [
              {
                step_id: "verify-step-1",
                checks: [
                  {
                    check_id: "chk-1",
                    type: "agent_response_includes",
                    category: "current_instructions",
                    description: "Verify standalone response.",
                    key_detail: "Standalone detail",
                  },
                ],
                memory_probes: [],
                oracle: {
                  calls: [{ server: "crm", tool: "lookup_account", arguments_json: '{"id":"A-1"}' }],
                  response: "Done.",
                },
              },
            ],
          },
        },
        {
          input_id: "state-only-rejected",
          tool_state: { crm: { accounts: [{ id: "A-1", tier: "gold" }] } },
          candidate_rejection_stage: "tool-state-gate",
          candidate_rejection_reason: "State schema mismatch",
        },
      ]),
    ),
  });

  // Row 1: Verifier-only row surfaces its step and checks in the storyboard
  const rows = page.getByRole("table", { name: "Dataset tasks" }).locator("tbody tr");
  await rows.nth(0).click();
  await expect(page.locator(".step-select")).toHaveCount(1);
  await expect(page.locator(".storyboard-detail")).toContainText("Verify standalone response.");
  await expect(page.locator(".storyboard-detail")).toContainText("crm.lookup_account");

  // Row 2: State-only discarded row defaults to Initial State, and Overview & Steps stays open when clicked
  await page.getByRole("button", { name: "Next →", exact: true }).click();
  await expect(page.getByRole("table", { name: "crm accounts" })).toBeVisible();
  await page.getByRole("tab", { name: "Overview & Steps", exact: true }).click();
  await expect(page.getByRole("tab", { name: "Overview & Steps", exact: true })).toHaveAttribute(
    "aria-selected",
    "true",
  );
  await expect(page.getByText("State schema mismatch", { exact: true })).toBeVisible();
});
