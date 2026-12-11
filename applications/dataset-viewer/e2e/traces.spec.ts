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

test("shows a single conversation with reasoning, tool calls, results, and raw data", async ({ page }) => {
  await openRows(page, [
    {
      scenario_description: "A generated scenario",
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
  await page.getByRole("button", { name: "Scenario traces (1)" }).click();
  const dialog = page.getByRole("dialog", {
    name: "Scenario traces",
    exact: true,
  });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("tablist")).toHaveCount(0);
  await expect(dialog.getByText("scenario_description__trace", { exact: true })).toBeVisible();
  await expect(dialog.getByRole("listitem")).toHaveCount(5);
  await expect(dialog.getByRole("listitem").nth(0)).toHaveAccessibleName("Message 1: system");
  await expect(dialog.getByRole("listitem").nth(4)).toHaveAccessibleName("Message 5: assistant");
  await dialog.getByRole("listitem").nth(0).locator("summary").first().click();
  await expect(dialog.getByText("Generate a scenario.", { exact: true })).toBeVisible();
  await dialog.getByText("Reasoning", { exact: true }).click();
  await expect(dialog.getByText("Look up the incident first.", { exact: true })).toBeVisible();
  await expect(dialog.getByText("Tool call: find_incident", { exact: true })).toBeVisible();
  await expect(dialog.getByRole("listitem").nth(2)).toContainText('"id":"INC-42"');
  await expect(dialog.getByRole("listitem").nth(3)).toContainText("call-1");
  await expect(dialog.getByText("Incident found.", { exact: true })).toBeVisible();
  await expect(dialog.getByRole("listitem").nth(4)).toContainText('"type": "custom"');
  await dialog.getByRole("listitem").nth(4).getByText("Raw message", { exact: true }).click();
  await expect(dialog.getByRole("listitem").nth(4)).toContainText("req-7");
  await dialog.getByText("Raw trace", { exact: true }).click();
  await expect(dialog.locator("details[open] > pre").last()).toContainText("req-7");
  await page.keyboard.press("Escape");
  await expect(dialog).not.toBeVisible();
  await expect(page.getByRole("button", { name: "Scenario traces (1)" })).toBeFocused();
});

test("groups component traces into tabs and makes trace-only components inspectable", async ({ page }) => {
  await openRows(page, [
    {
      scenario_description: "A scenario without traces",
      blueprint: { title: "Blueprint without traces" },
      dataset_task: { steps: [{ step_id: "step-a" }] },
      dataset_task__trace: trace("Task generation response"),
      task_semantic_quality__trace: trace("Task judge response"),
      tool_state__crm__trace: trace("CRM seed response"),
      tool_state__tickets__trace: trace("Tickets seed response"),
      verifier_checks__trace: trace("Checks response"),
      "verifier_oracles__step-a__trace": JSON.stringify(trace("Oracle step response")),
    },
  ]);
  await expect(page.getByRole("button", { name: /Scenario traces/ })).toHaveCount(0);
  await page.getByRole("tab", { name: /^Blueprint —/ }).click();
  await expect(page.getByRole("button", { name: /Blueprint traces/ })).toHaveCount(0);
  for (const [component, first, second, response, column] of [
    ["Task", "Generation", "Judge", "Task judge response", "task_semantic_quality__trace"],
    [
      "Initial state",
      "Generation · crm",
      "Generation · tickets",
      "Tickets seed response",
      "tool_state__tickets__trace",
    ],
    ["Verifier", "Checks", "Oracle · Step 1", "Oracle step response", "verifier_oracles__step-a__trace"],
  ]) {
    await page.getByRole("tab", { name: new RegExp(`^${component} —`) }).click();
    await page.getByRole("button", { name: `${component} traces (2)` }).click();
    const dialog = page.getByRole("dialog", {
      name: `${component} traces`,
      exact: true,
    });
    await expect(dialog.getByRole("tab", { name: first, exact: true })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    await dialog.getByRole("tab", { name: second, exact: true }).click();
    await expect(dialog.getByText(response, { exact: true })).toBeVisible();
    await expect(dialog.getByText(column, { exact: true })).toBeVisible();
    await expect(dialog.getByRole("listitem")).toHaveCount(1);
    await page.keyboard.press("Escape");
    await expect(dialog).not.toBeVisible();
  }
});

test("labels empty and malformed traces and changes traces when selecting another row", async ({ page }) => {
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
  await page.getByRole("button", { name: "Scenario traces (2)" }).click();
  const dialog = page.getByRole("dialog", {
    name: "Scenario traces",
    exact: true,
  });
  await expect(dialog.getByText("No messages were recorded in this trace.")).toBeVisible();
  await dialog.getByRole("tab", { name: "Judge", exact: true }).click();
  await expect(dialog.getByRole("alert")).toContainText("This trace is not a message list.");
  await dialog.getByText("Raw trace", { exact: true }).click();
  await expect(dialog.getByText("invalid trace", { exact: true })).toBeVisible();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Next row", exact: true }).click();
  await page.getByRole("button", { name: "Scenario traces (1)" }).click();
  await expect(dialog.getByText("Second row response", { exact: true })).toBeVisible();
  await expect(dialog.getByRole("tablist")).toHaveCount(0);
});

test("shows attempt averages and row counts without traces, and shares column counts across named traces", async ({
  page,
}) => {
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
  const averages = page.getByRole("table", { name: "Average attempts per column" });
  const scenario = averages.getByRole("row").filter({ hasText: "scenario_description" });
  await expect(scenario).toContainText("2 / 3");
  await expect(scenario).toContainText("3.00");
  await expect(page.getByLabel("Row attempts")).toContainText("scenario_description: 1 attempt");
  await page.getByRole("tab", { name: /^Initial state —/ }).click();
  await page.getByRole("button", { name: "Initial state traces (2)" }).click();
  const dialog = page.getByRole("dialog", { name: "Initial state traces", exact: true });
  await expect(dialog).toContainText("Column attempts (tool_state): 3");
  await dialog.getByRole("tab", { name: "Generation · tickets", exact: true }).click();
  await expect(dialog).toContainText("Column attempts (tool_state): 3");
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Next row", exact: true }).click();
  await expect(page.getByLabel("Row attempts")).toContainText("scenario_description: 5 attempts");
  await page.getByRole("button", { name: "Next row", exact: true }).click();
  await expect(page.getByLabel("Row attempts")).toContainText("scenario_description: unavailable");
  await expect(scenario).toContainText("3.00");
});
