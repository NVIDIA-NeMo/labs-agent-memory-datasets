/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { test, expect, type Page } from "@playwright/test";

async function openRows(page: Page, rows: unknown[]) {
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "traces.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(rows)),
  });
}

const trace = (text: string) => [{ role: "assistant", content: [{ type: "text", text }] }];

test("shows a single conversation with reasoning, tool calls, results, and raw data in the non-modal trace panel", async ({
  page,
}) => {
  await openRows(page, [
    {
      scenario_description: "A generated scenario",
      dataset_task: {
        title: "Trace task",
        steps: [
          { step_id: "s1", name: "First step", workload: { user_turns: ["Do first."] } },
          { step_id: "s2", name: "Second step", workload: { user_turns: ["Do second."] } },
        ],
      },
      scenario_description__trace: [
        { role: "system", content: "Generate a scenario." },
        {
          role: "user",
          content: [{ type: "text", text: "Find the incident." }],
        },
        {
          role: "assistant",
          content: [],
          reasoning_content: "Look up the incident first.",
          tool_calls: [
            {
              id: "call-1",
              type: "function",
              function: { name: "find_incident", arguments: '{"id":"INC-42"}' },
            },
          ],
        },
        {
          role: "tool",
          tool_call_id: "call-1",
          content: [{ type: "text", text: "Incident found." }],
        },
        {
          role: "assistant",
          content: [
            { type: "text", text: "Scenario complete." },
            { type: "custom", value: 42 },
          ],
          metadata: { request_id: "req-7" },
        },
      ],
    },
  ]);
  await page.getByRole("button", { name: "View traces (1)", exact: true }).click();
  const drawer = page.getByRole("complementary", { name: "Generation traces and reasoning" });
  await expect(drawer).toBeVisible();
  await expect(drawer.getByText("scenario_description__trace", { exact: true })).toBeVisible();
  await expect(drawer.getByRole("listitem")).toHaveCount(5);
  await drawer.getByRole("listitem").nth(0).locator("summary").first().click();
  await expect(drawer.getByText("Generate a scenario.", { exact: true })).toBeVisible();
  await expect(drawer.getByText("Look up the incident first.", { exact: true })).toBeVisible();
  await expect(drawer.getByText("Tool call: find_incident", { exact: true })).toBeVisible();
  await expect(drawer.getByRole("listitem").nth(2)).toContainText('"id": "INC-42"');
  await expect(drawer.getByRole("listitem").nth(3)).toContainText("call-1");
  await expect(drawer.getByText("Incident found.", { exact: true })).toBeVisible();
  await expect(drawer.getByRole("listitem").nth(4)).toContainText('"type": "custom"');
  await drawer.getByRole("listitem").nth(4).getByText("Raw message", { exact: true }).click();
  await expect(drawer.getByRole("listitem").nth(4)).toContainText("req-7");
  await drawer.getByText("Raw trace", { exact: true }).click();
  await expect(drawer.locator("details[open] > pre").last()).toContainText("req-7");

  // Non-modal: the underlying storyboard remains interactive while the trace side panel is open.
  await page.locator(".step-select").nth(1).click();
  await expect(page.locator(".storyboard-detail").getByRole("heading", { name: "Second step" })).toBeVisible();
  await expect(drawer).toBeVisible();

  await page.keyboard.press("Escape");
  await expect(drawer).not.toBeVisible();
});

test("groups component traces into stage tabs and discovers extracted reasoning columns", async ({ page }) => {
  await openRows(page, [
    {
      scenario_description: "A scenario without traces",
      blueprint: { title: "Blueprint without traces" },
      blueprint__reasoning_content: "Deliberated on memory dependency placement.",
      dataset_task: { steps: [{ step_id: "step-a", name: "Step A", workload: { user_turns: ["Do A"] } }] },
      dataset_task__trace: trace("Task generation response"),
      task_semantic_quality__trace: trace("Task judge response"),
      tool_state__crm__trace: trace("CRM seed response"),
      tool_state__tickets__trace: trace("Tickets seed response"),
      verifier_checks__trace: trace("Checks response"),
      "verifier_oracles__step-a__trace": JSON.stringify(trace("Oracle step response")),
    },
  ]);
  await page.getByRole("button", { name: "View traces (7)", exact: true }).click();
  const drawer = page.getByRole("complementary", { name: "Generation traces and reasoning" });
  await expect(drawer).toBeVisible();

  for (const [stageTab, first, second, response, column] of [
    ["Task (2)", "Generation", "Judge", "Task judge response", "task_semantic_quality__trace"],
    ["Initial state (2)", "Generation · crm", "Generation · tickets", "Tickets seed response", "tool_state__tickets__trace"],
    ["Verifier (2)", "Checks", "Oracle · Step 1", "Oracle step response", "verifier_oracles__step-a__trace"],
  ]) {
    await drawer.getByRole("tab", { name: stageTab, exact: true }).click();
    await expect(drawer.getByRole("tab", { name: first, exact: true })).toHaveAttribute("aria-selected", "true");
    await drawer.getByRole("tab", { name: second, exact: true }).click();
    await expect(drawer.getByText(response, { exact: true })).toBeVisible();
    await expect(drawer.getByText(column, { exact: true })).toBeVisible();
  }

  await drawer.getByRole("tab", { name: "Extracted reasoning (1)", exact: true }).click();
  await expect(drawer.getByText("Deliberated on memory dependency placement.", { exact: true })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(drawer).not.toBeVisible();
});

test("labels empty and malformed traces and updates traces when navigating to the next row", async ({ page }) => {
  await openRows(page, [
    {
      scenario_description: "First scenario",
      scenario_description__trace: [],
      scenario_semantic_quality__trace: "invalid trace",
    },
    {
      scenario_description: "Second scenario",
      scenario_description__trace: trace("Second row response"),
    },
  ]);
  await page.getByRole("table", { name: "Dataset tasks" }).locator("tbody tr").first().click();
  await page.getByRole("button", { name: "View traces (2)", exact: true }).click();
  const drawer = page.getByRole("complementary", { name: "Generation traces and reasoning" });
  await expect(drawer.getByText("No messages were recorded in this trace.")).toBeVisible();
  await drawer.getByRole("tab", { name: "Judge", exact: true }).click();
  await expect(drawer.getByRole("alert")).toContainText("This trace is not a message list.");
  await drawer.getByText("Raw trace", { exact: true }).click();
  await expect(drawer.getByText("invalid trace", { exact: true })).toBeVisible();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Next →", exact: true }).click();
  await page.getByRole("button", { name: "View traces (1)", exact: true }).click();
  await expect(drawer.getByText("Second row response", { exact: true })).toBeVisible();
});

test("shows attempt averages in Overview and column attempt badges inside traces", async ({ page }) => {
  await openRows(page, [
    {
      scenario_description: "First",
      scenario_description__attempts: 1,
      tool_state__attempts: 3,
      tool_state__crm__trace: trace("CRM state"),
      tool_state__tickets__trace: trace("Ticket state"),
    },
    { scenario_description: "Second", scenario_description__attempts: 5 },
    { scenario_description: "Missing", scenario_description__attempts: null },
  ]);
  await page.getByRole("button", { name: "Overview", exact: true }).click();
  const averages = page.getByRole("table", { name: "Average attempts per column" });
  const scenario = averages.getByRole("row").filter({ hasText: "scenario_description" });
  await expect(scenario).toContainText("2 / 3");
  await expect(scenario).toContainText("3.00");

  await page.getByRole("button", { name: /^Tasks/ }).click();
  await page.getByRole("table", { name: "Dataset tasks" }).locator("tbody tr").first().click();
  await page.getByRole("button", { name: "View traces (2)", exact: true }).click();
  const drawer = page.getByRole("complementary", { name: "Generation traces and reasoning" });
  await expect(drawer).toContainText("3 attempts");
  await drawer.getByRole("tab", { name: "Generation · tickets", exact: true }).click();
  await expect(drawer).toContainText("3 attempts");
});
