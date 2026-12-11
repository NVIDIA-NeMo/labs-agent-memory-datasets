/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { editInspector } from "./inspector";
import { selectNativeDataset } from "./nativePicker";
import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";
import { parquetFixture } from "../testParquet";
import { demo } from "../src/demo";

test("opens a run, shows recorded yields and rejected rows, and returns to its final editor", async ({
  page,
}, info) => {
  const root = info.outputPath("run");
  await fs.mkdir(path.join(root, "dataset"), { recursive: true });
  await fs.mkdir(path.join(root, "stage-2-gate/filter"), { recursive: true });
  await fs.writeFile(path.join(root, "dataset/output.json"), JSON.stringify(demo()));
  const metrics = {
    attempt_metrics: { columns: [{ stage: "gate", column: "scenario_description", row_count: 4,
      recorded_count: 4, total_attempts: 10, average_attempts: 2.5 }] },
    yield_metrics: {
      overall: { input_count: 4, forwarded_count: 1, rejected_count: 3, yield_rate: 0.25 },
      stages: [{ stage: "gate", input_count: 4, forwarded_count: 1, rejected_count: 3, yield_rate: 0.25 }],
    },
  };
  await fs.writeFile(path.join(root, "metrics.json"), JSON.stringify(metrics));
  await fs.writeFile(
    path.join(root, "stage-2-gate/filter/rejected.parquet"),
    parquetFixture([
      {
        input_id: "failed-1",
        scenario_description:
          "## Generated scenario\n\nA rejected scenario\n\n- **Remember** the launch decision.\n- Reuse it later.",
        candidate_rejection_stage: "gate",
        candidate_rejection_reason: "Missing memory dependency",
        candidate_rejection_criteria: JSON.stringify([
          {
            name: "memory_dependency",
            score: 0,
            min_score: 1,
            explanation: "The scenario has no reusable fact.",
          },
        ]),
      },
    ]),
  );
  await page.goto("/");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await selectNativeDataset(page, root);
  await expect(page.getByRole("heading", { name: "The Atlas launch" })).toBeVisible();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Final dataset edits stay here.");
  await page.getByRole("tab", { name: "Generation Pipeline Details", exact: true }).click();
  await expect(page.getByText("Overall yield: 25.0%", { exact: true })).toBeVisible();
  await expect(page.getByRole("table", { name: "Stage yield" })).toContainText("gate");
  const attempts = page.getByRole("table", { name: "Average attempts per column" });
  await expect(attempts).toContainText("2.50");
  await expect(attempts).toContainText("4 / 4");
  await page.getByText("Rejected (1)", { exact: true }).click();
  await expect(attempts).toContainText("2.50");
  await expect(page.getByText("A rejected scenario", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Generated scenario", exact: true })).toBeVisible();
  await expect(page.locator(".scenario-markdown li")).toHaveCount(2);
  await expect(page.locator(".scenario-markdown strong")).toHaveText("Remember");
  await expect(page.getByText("Rejected at gate", { exact: true })).toBeVisible();
  await expect(page.getByText("The scenario has no reusable fact.", { exact: true })).toBeVisible();
  await expect(page.getByText("Score: 0 · Required: 1", { exact: true })).toBeVisible();
  await page.getByText("Successful (1)", { exact: true }).click();
  await expect(page.getByRole("heading", { name: "Synthesized content" })).toBeVisible();
  await expect(page.getByText("Why this row was rejected", { exact: true })).not.toBeVisible();
  await page.getByRole("button", { name: "Inspect rejected rows at gate" }).click();
  await expect(page.getByText("A rejected scenario", { exact: true })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Rejection stage", exact: true })).toHaveValue("gate");
  await page.getByRole("tab", { name: "View & Edit Dataset", exact: true }).click();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue("Final dataset edits stay here.");
  expect(JSON.parse(await fs.readFile(path.join(root, "dataset/output.json"), "utf8"))).toEqual(demo());
});

test("opens an unfinished run and reads its stage output without an editable final dataset", async ({
  page,
}, info) => {
  const root = info.outputPath("partial");
  const stage = path.join(root, "stage-1-scenario/parquet-files");
  await fs.mkdir(stage, { recursive: true });
  await fs.writeFile(
    path.join(stage, "batch.parquet"),
    parquetFixture([{ scenario_description: "Still generating blueprints" }]),
  );
  await page.goto("/");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await selectNativeDataset(page, root);
  await expect(page.getByRole("tab", { name: "View & Edit Dataset", exact: true })).toBeDisabled();
  await expect(page.getByText("Still generating blueprints", { exact: true })).toBeVisible();
  await expect(page.getByText("Stage output — outcome not recorded", { exact: true })).toBeVisible();
  await expect(page.getByRole("tab", { name: "Scenario — Not assessed", exact: true })).toBeVisible();
  await page.getByText("Successful (0)", { exact: true }).click();
  await expect(page.getByText("No rows match these filters.")).toBeVisible();
});

test("shows separate accepted and rejected indicators on synthesized content tabs", async ({ page }) => {
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "rejected-task.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify([
        {
          scenario_description: "A scenario that passed its gate.",
          blueprint: { title: "An accepted blueprint" },
          dataset_task: {
            title: "A rejected task",
            steps: Array.from({ length: 20 }, (_, i) => ({
              step_id: `step-${i + 1}`,
              name: i === 14 ? "Process the new batch" : `Generated step ${i + 1}`,
              workload: {
                user_turns: [
                  i === 14
                    ? "Grant external write access only to Partner Deliverables."
                    : `Instruction for step ${i + 1}.`,
                ],
              },
            })),
          },
          candidate_rejection_stage: "task-semantic-gate",
          candidate_rejection_reason: "The task restates the fact to remember.",
          candidate_rejection_detail:
            "Step 15 restates the external write policy instead of requiring recall.",
        },
      ]),
    ),
  });
  await expect(page.getByRole("tab", { name: "Task — Rejected", exact: true })).toBeVisible();
  await expect(page.getByRole("tab", { name: "Blueprint — Accepted", exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "Scenario — Accepted", exact: true }).click();
  await expect(page.getByText("A scenario that passed its gate.", { exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "Task — Rejected", exact: true }).click();
  await expect(page.getByRole("article")).toHaveCount(20);
  await expect(page.locator(".task-step-rejected")).toHaveCount(1);
  await expect(page.locator(".task-step-rejected")).toContainText("Step 15 · Process the new batch");
  await expect(page.locator(".task-step-rejected")).toContainText(
    "Grant external write access only to Partner Deliverables.",
  );
  await page.getByRole("button", { name: "Jump to step 15", exact: true }).click();
  await expect(
    page.getByRole("article", { name: "Step 15 · Process the new batch", exact: true }),
  ).toBeFocused();
});

test("displays blueprint briefs, follows memory dependencies, and highlights rejected briefs", async ({
  page,
}) => {
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "rejected-blueprint.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify([
        {
          scenario_description: "Remember the agreed launch owner.",
          blueprint: {
            title: "Launch ownership",
            description: "Recall the **owner** in a later step.",
            stressors: ["continuity_recall"],
            step_briefs: [
              {
                summary: "Establish the launch owner.",
                key_details: ["Maya owns the launch."],
                write_dependency_ids: ["dep-owner"],
                read_dependency_ids: [],
              },
              {
                summary: "Review the release schedule.",
                key_details: [],
                write_dependency_ids: [],
                read_dependency_ids: [],
              },
              {
                summary: "Ask Maya to approve the launch.",
                key_details: ["Use the earlier ownership decision."],
                write_dependency_ids: [],
                read_dependency_ids: ["dep-owner"],
              },
            ],
            dependencies: [
              {
                dependency_id: "dep-owner",
                fact: "Maya is the launch owner.",
                written_in_step_index: 1,
                read_in_step_indices: [3],
              },
            ],
          },
          candidate_rejection_stage: "task-blueprint-semantic-gate",
          candidate_rejection_reason: "The brief leaks the owner.",
          candidate_rejection_criteria: JSON.stringify([
            {
              column: "task_blueprint_semantic_quality.memory.score",
              explanation: "Step 3 names the owner instead of requiring recall.",
            },
          ]),
        },
      ]),
    ),
  });
  await page.getByRole("tab", { name: "Blueprint — Rejected", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Launch ownership", exact: true })).toBeVisible();
  const briefs = page.getByRole("region", { name: "Blueprint steps", exact: true });
  await expect(briefs.getByRole("article")).toHaveCount(3);
  await expect(briefs.locator(".task-step-rejected")).toContainText("Blueprint step 3");
  await expect(briefs.locator(".task-step-rejected")).toContainText(
    "Step 3 names the owner instead of requiring recall.",
  );
  await expect(briefs.getByText("Use the earlier ownership decision.", { exact: true })).toBeVisible();
  const dependencies = page.getByRole("region", { name: "Blueprint memory dependencies", exact: true });
  await expect(dependencies.getByText("Maya is the launch owner.", { exact: true })).toBeVisible();
  await dependencies.getByRole("button", { name: "Established at step 1", exact: true }).click();
  await expect(briefs.getByRole("article", { name: "Blueprint step 1", exact: true })).toBeFocused();
  await dependencies.getByRole("button", { name: "Recalled at step 3", exact: true }).click();
  await expect(briefs.getByRole("article", { name: "Blueprint step 3", exact: true })).toBeFocused();
});

test("displays initial state as searchable, paginated collection tables", async ({ page }) => {
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "initial-state.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify([
        {
          tool_state: {
            "fake-documents": {
              users: Array.from({ length: 26 }, (_, i) => ({
                id: `u${i + 1}`,
                name: `User${i + 1}`,
                external: false,
                ...(i === 25 ? { note: null } : {}),
              })),
              documents: [
                { id: "doc", title: "Launch plan", tags: ["internal"], metadata: { owner: "Maya" } },
              ],
              permissions: [],
            },
          },
        },
      ]),
    ),
  });
  await expect(page.getByRole("tab", { name: "Initial state — Not assessed", exact: true })).toBeVisible();
  const users = page.getByRole("table", { name: "fake-documents users", exact: true });
  await expect(users.getByRole("row")).toHaveCount(26);
  await expect(users.getByRole("columnheader", { name: "note", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "2", exact: true }).click();
  await expect(users.getByRole("row")).toHaveCount(2);
  await expect(users.getByRole("cell", { name: "User26", exact: true })).toBeVisible();
  await expect(users.getByRole("cell", { name: "null", exact: true })).toBeVisible();
  await page.getByRole("textbox", { name: "Search initial state", exact: true }).fill("User1");
  await expect(users.getByRole("cell", { name: "User1", exact: true })).toBeVisible();
  await expect(users.getByRole("cell", { name: "User26", exact: true })).not.toBeVisible();
  await page.getByRole("textbox", { name: "Search initial state", exact: true }).fill("");
  await expect(page.getByText("This collection is empty.", { exact: true })).toBeVisible();
  const documents = page.getByRole("table", { name: "fake-documents documents", exact: true });
  await expect(documents).toContainText('"internal"');
  await expect(documents).toContainText('"owner": "Maya"');
});

test("shows verifier checks, memory expectations, ordered oracle calls, and task context", async ({
  page,
}) => {
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "verifier.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify([
        {
          dataset_task: {
            steps: [
              {
                step_id: "a",
                name: "Establish the plan",
                workload: { user_turns: ["Store the launch decision."] },
              },
              {
                step_id: "b",
                name: "Recall the plan",
                workload: { user_turns: ["Apply the earlier plan."] },
              },
              { step_id: "c", name: "Missing verification" },
            ],
          },
          blueprint: { dependencies: [{ dependency_id: "dep-owner", fact: "Maya owns the launch." }] },
          verifier: {
            steps: [
              {
                step_id: "b",
                checks: [
                  {
                    check_id: "permission",
                    type: "tool_state",
                    category: "memory_application",
                    description: "Document remains read-only.",
                    server: "fake-documents",
                    role: "invariant",
                    query: "SELECT role FROM permissions",
                    weight: 2,
                  },
                ],
                memory_probes: [{ probe_id: "dep-owner", expected_in: "read" }],
                oracle: {
                  calls: [{ server: "fake-documents", tool: "set_permission", arguments_json: "{" }],
                },
              },
              {
                step_id: "a",
                checks: [
                  {
                    check_id: "plan",
                    type: "agent_response_includes",
                    category: "current_instructions",
                    description: "Confirm the named plan.",
                    key_detail: "Plan Alpha",
                    weight: 1,
                  },
                ],
                memory_probes: [
                  { probe_id: "dep-owner", expected_in: "write", description: "Remember the launch owner." },
                ],
                oracle: {
                  calls: [
                    { server: "fake-documents", tool: "list_documents", arguments_json: "{}" },
                    {
                      server: "fake-documents",
                      tool: "set_permission",
                      arguments_json: '{"document_id":"doc-1","role":"reader"}',
                    },
                  ],
                  response: "## Plan stored\n\n**Plan Alpha** is ready.",
                },
              },
              { step_id: "unknown", checks: [], memory_probes: [] },
            ],
          },
        },
      ]),
    ),
  });
  await page.getByRole("tab", { name: "Verifier — Not assessed", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Verification plan", exact: true })).toBeVisible();
  await expect(page.getByText("Task steps 3 have no verifier entry.", { exact: true })).toBeVisible();
  await expect(page.getByRole("region", { name: "Verifier task context", exact: true })).toContainText(
    "Store the launch decision.",
  );
  const checks = page.getByRole("region", { name: "Completion checks", exact: true });
  await expect(checks).toContainText("Plan Alpha");
  await checks.getByText("Verification details", { exact: true }).click();
  await expect(checks).toContainText("Current instructions");
  const memory = page.getByRole("region", { name: "Memory probes", exact: true });
  await expect(memory).toContainText("Store this fact");
  await expect(memory).toContainText("Maya owns the launch.");
  await expect(page.getByRole("table", { name: "Call 2 arguments", exact: true })).toContainText("doc-1");
  await expect(page.getByRole("heading", { name: "Plan stored", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Step 2 · Recall the plan", exact: true }).click();
  await expect(checks.getByText("State query", { exact: true })).toBeHidden();
  await checks.getByText("Verification details", { exact: true }).click();
  await expect(checks.getByText("State query", { exact: true })).toBeVisible();
  await expect(checks).toContainText("SELECT role FROM permissions");
  await expect(checks).toContainText("Invariant");
  await expect(checks).toContainText("Memory application");
  await expect(memory).toContainText("Recall this fact");
  await expect(page.getByText("Invalid argument JSON", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Unmatched · Unmatched task step", exact: true }).click();
  await expect(checks).toContainText("No completion checks are recorded for this step.");
  await expect(memory).toContainText("No memory probes are recorded for this step.");
});

test("opens a file using the browser native file picker fallback", async ({ page }) => {
  await page.goto("/");
  await page.evaluate(() =>
    Object.defineProperty(window, "showOpenFilePicker", { value: undefined, configurable: true }),
  );
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  const choosing = page.waitForEvent("filechooser");
  await page.getByRole("menuitem", { name: "Open file…", exact: true }).click();
  const rows = demo();
  rows[0].dataset_task.title = "Dataset from computer";
  await (
    await choosing
  ).setFiles({
    name: "uploaded.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(rows)),
  });
  await expect(page.getByRole("heading", { name: "Dataset from computer", exact: true })).toBeVisible();
});

test("explains file and folder choices and opens a complete run from help", async ({ page }, info) => {
  const root = info.outputPath("help-run");
  await fs.mkdir(path.join(root, "dataset"), { recursive: true });
  const rows = demo();
  rows[0].dataset_task.title = "Run opened from help";
  await fs.writeFile(path.join(root, "dataset/output.json"), JSON.stringify(rows));
  await fs.writeFile(
    path.join(root, "metrics.json"),
    JSON.stringify({
      yield_metrics: { overall: { input_count: 2, forwarded_count: 1, rejected_count: 1, yield_rate: 0.5 } },
    }),
  );
  await page.goto("/");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await page.getByRole("menuitem", { name: "Which dataset should I open?", exact: true }).click();
  const help = page.getByRole("dialog", { name: "Which dataset should I open?", exact: true });
  await expect(help.getByText("dataset/output.json", { exact: true })).toBeVisible();
  await expect(help.getByText("dataset/batch_00000.parquet", { exact: true })).toBeVisible();
  await expect(help.getByText("artifacts/first-run", { exact: true })).toBeVisible();
  await help.getByRole("button", { name: "Got it", exact: true }).click();
  await expect(help).not.toBeVisible();
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await page.getByRole("menuitem", { name: "Which dataset should I open?", exact: true }).click();
  const choosing = page.waitForEvent("filechooser");
  await help.getByRole("button", { name: "Open run folder…", exact: true }).click();
  await (await choosing).setFiles(root);
  await expect(page.getByRole("heading", { name: "Run opened from help", exact: true })).toBeVisible();
  await expect(help).not.toBeVisible();
  await page.getByRole("tab", { name: "Generation Pipeline Details", exact: true }).click();
  await expect(page.getByText("Overall yield: 50.0%", { exact: true })).toBeVisible();
});
