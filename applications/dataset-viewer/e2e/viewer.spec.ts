/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { browserWorkflowTests } from "./browserWorkflow";
import { editInspector } from "./inspector";
import { selectNativeDataset, linkNativeSave } from "./nativePicker";
import { test, expect, type Page } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";
import { demo } from "../src/demo";
import { addStep, type Row } from "../src/model";

async function downloadRows(page: Page): Promise<Row[]> {
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON", exact: true }).click();
  return JSON.parse(await fs.readFile((await (await download).path())!, "utf8"));
}

test("edits and exports the graph, restores changes, and manages step order and tools", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "The Atlas launch" })).toBeVisible();
  await expect(page.locator(".react-flow__node")).toHaveCount(7);
  await editInspector(page);
  await page
    .getByLabel("Instruction", { exact: true })
    .fill("Use the agreed Thursday date and Maya as owner.");
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue(/We agreed/);
  await page.getByRole("button", { name: "Redo", exact: true }).click();
  await page.getByRole("button", { name: "Move step 3 up" }).click();
  await expect(page.locator(".step-select").nth(1)).toContainText("Write the customer update");
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await page.getByRole("button", { name: "+ Memory dependency" }).click();
  await page.getByLabel("Canonical fact", { exact: true }).fill("The release uses the Atlas checklist.");
  await page.getByRole("button", { name: "Connect fact", exact: true }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(8);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON" }).click();
  const file = await (await download).path();
  const fs = await import("node:fs/promises");
  const rows = JSON.parse(await fs.readFile(file!, "utf8"));
  expect(rows[0].blueprint.dependencies).toHaveLength(4);
  expect(rows[0].dataset_task.steps[0].workload.user_turns[0]).toContain("agreed Thursday");
  await page.getByRole("tab", { name: "Task environment" }).click();
  await expect(page.getByLabel("greenhouse", { exact: true })).toBeVisible();
  await page.getByLabel("greenhouse", { exact: true }).check();
  const enabled = (await downloadRows(page))[0];
  expect(enabled.dataset_task.environment?.mcp_servers).toEqual([{ name: "greenhouse", tools: null }]);
  await page.getByLabel("greenhouse", { exact: true }).uncheck();
  const disabled = (await downloadRows(page))[0];
  expect(disabled.dataset_task.environment?.mcp_servers).toEqual([]);
  expect(disabled.tool_state).toEqual(enabled.tool_state);
  expect(errors).toEqual([]);
});

for (const viewport of [
  { width: 1440, height: 800 },
  { width: 1000, height: 700 },
]) {
  test(`keeps the last step and Add step accessible in a long sequence at ${viewport.width}×${viewport.height}`, async ({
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
    const sidebar = page.locator(".sidebar");
    const last = sidebar.locator(".step-select").last();
    await expect(sidebar.locator(".step-select")).toHaveCount(40);
    await last.scrollIntoViewIfNeeded();
    await last.click();
    await editInspector(page);
    await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue("Instruction for step 40.");
    const add = sidebar.getByRole("button", { name: "+ Add step", exact: true });
    await expect(last).toBeInViewport();
    await expect(add).toBeInViewport();
    const lastBox = (await last.boundingBox())!;
    const addBox = (await add.boundingBox())!;
    const sidebarBox = (await sidebar.boundingBox())!;
    expect(lastBox.y + lastBox.height).toBeLessThanOrEqual(addBox.y);
    expect(addBox.y + addBox.height).toBeLessThanOrEqual(sidebarBox.y + sidebarBox.height);
    await add.click();
    await expect(page.getByRole("dialog", { name: "Add a task step", exact: true })).toBeVisible();
  });
}

test("reviews a synthesized step before inserting and removing it", async ({ page }) => {
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: { llm: true } }));
  await page.route("**/api/catalog", (route) =>
    route.fulfill({ json: { servers: [], domain: "example", llm: true } }),
  );
  const proposal = {
    name: "Review the decision",
    instruction: "Review our earlier launch decision.",
    summary: "Recall the launch decision and confirm readiness.",
    key_details: ["Recall the owner"],
    checks: [
      {
        check_id: "owner",
        type: "agent_response_includes",
        category: "memory_application",
        description: "Names the agreed owner.",
        key_detail: "Maya",
      },
      {
        check_id: "date",
        type: "agent_response_includes",
        category: "memory_application",
        description: "Uses the agreed launch date.",
        key_detail: "Thursday",
      },
    ],
  };
  await page.route("**/api/draft", (route) => route.fulfill({ json: proposal }));
  await page.goto("/");
  await page.getByRole("button", { name: "+ Add step", exact: true }).click();
  await page.getByRole("textbox", { name: "Facts this step recalls" }).fill("Maya");
  await page.getByRole("option", { name: "Maya is the Atlas launch owner." }).click();
  await page.getByLabel("New step instruction").fill("Review our earlier launch decision.");
  await page.getByRole("button", { name: "Help draft metadata with LLM" }).click();
  await expect(page.getByLabel("New step name")).toHaveValue("Review the decision");
  await expect(page.locator(".step-select")).toHaveCount(4);
  await page.getByRole("button", { name: "Review complete · insert step" }).click();
  await expect(page.locator(".step-select")).toHaveCount(5);
  const inserted = (await downloadRows(page))[0];
  const step = inserted.dataset_task.steps[1];
  expect(step.name).toBe(proposal.name);
  expect(step.workload.user_turns).toEqual([proposal.instruction]);
  expect(inserted.blueprint.step_briefs[1]).toEqual({
    summary: proposal.summary,
    key_details: proposal.key_details,
    read_dependency_ids: ["dep-owner"],
    write_dependency_ids: [],
  });
  expect(inserted.verifier!.steps[1]).toMatchObject({
    step_id: step.step_id,
    checks: proposal.checks,
    memory_probes: [
      { probe_id: "dep-owner", expected_in: "read", description: "Maya is the Atlas launch owner." },
    ],
  });
  await page.getByRole("button", { name: "Delete step 2", exact: true }).click();
  await page.getByRole("button", { name: "Remove step and affected facts" }).click();
  await expect(page.locator(".step-select")).toHaveCount(4);
  const removed = (await downloadRows(page))[0];
  expect(removed.dataset_task.steps).toEqual(demo()[0].dataset_task.steps);
  expect(removed.blueprint).toEqual(demo()[0].blueprint);
  expect(removed.verifier).toEqual(demo()[0].verifier);
});

test("connects a fact from graph handles and removes an individual recall", async ({ page }) => {
  await page.goto("/");
  const source = page.locator('[data-id="fact:dep-timing"] .react-flow__handle-right');
  const target = page.locator('[data-id="step:step-4"] .react-flow__handle-left');
  const a = await source.boundingBox();
  const b = await target.boundingBox();
  expect(a).toBeTruthy();
  expect(b).toBeTruthy();
  await page.mouse.move(a!.x + a!.width / 2, a!.y + a!.height / 2);
  await page.mouse.down();
  await page.mouse.move(b!.x + b!.width / 2, b!.y + b!.height / 2, { steps: 20 });
  await page.mouse.up();
  await expect(page.getByRole("heading", { name: "Connect a memory dependency" })).toBeVisible();
  await page.getByRole("button", { name: "Connect fact", exact: true }).click();
  await page.locator('[data-id="fact:dep-timing"]').click();
  await editInspector(page);
  const reader = page.getByLabel("4. Review the launch", { exact: true });
  await expect(reader).toBeChecked();
  await reader.uncheck();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON" }).click();
  const fs = await import("node:fs/promises");
  const rows = JSON.parse(await fs.readFile((await (await download).path())!, "utf8"));
  expect(
    rows[0].blueprint.dependencies.find((d: { dependency_id: string }) => d.dependency_id === "dep-timing")
      .read_in_step_indices,
  ).toEqual([2, 3]);
});

test("keeps an imported instruction through reload and saves it back to the existing file", async ({
  page,
}, info) => {
  const file = info.outputPath("existing.json");
  const original = { rows: demo(), metadata: { preserve: "run metadata" } };
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(file, JSON.stringify(original));
  let downloads = 0;
  page.on("download", () => downloads++);
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "existing.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(original)),
  });
  await expect(
    page
      .getByRole("region", { name: "Dataset file", exact: true })
      .getByText("existing.json", { exact: true }),
  ).toBeVisible();
  await editInspector(page);
  await page
    .getByLabel("Instruction", { exact: true })
    .fill("An instruction kept through reload and saved in place.");
  page.once("dialog", (dialog) => dialog.accept());
  await page.reload();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue(
    "An instruction kept through reload and saved in place.",
  );
  await linkNativeSave(page, file);
  await page.getByRole("button", { name: "Save dataset", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible({ timeout: 20000 });
  const saved = JSON.parse(await fs.readFile(file, "utf8"));
  await expect(
    page
      .getByRole("region", { name: "Dataset file", exact: true })
      .getByText(path.basename(file), { exact: true }),
  ).toBeVisible();
  expect(saved.metadata).toEqual(original.metadata);
  expect(saved.rows[0].dataset_task.steps[0].workload.user_turns).toEqual([
    "An instruction kept through reload and saved in place.",
  ]);
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("A second change to the same file.");
  await page.getByRole("button", { name: "Save dataset", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible({ timeout: 20000 });
  expect(
    JSON.parse(await fs.readFile(file, "utf8")).rows[0].dataset_task.steps[0].workload.user_turns,
  ).toEqual(["A second change to the same file."]);
  expect(await fs.readdir(path.dirname(file))).toEqual(["existing.json"]);
  expect(downloads).toBe(0);
});

test("opens a workspace dataset for direct saves and protects external changes", async ({ page }, info) => {
  const file = info.outputPath("source.json");
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(file, JSON.stringify(demo()));
  await page.goto("/");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await selectNativeDataset(page, file);
  const fileBar = page.getByRole("region", { name: "Dataset file", exact: true });
  await expect(fileBar.getByText(path.basename(file), { exact: true })).toBeVisible();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Saved directly to the selected dataset.");
  await page.getByRole("button", { name: "Save dataset", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible({ timeout: 20000 });
  const external = JSON.parse(await fs.readFile(file, "utf8"));
  external[0].dataset_task.title = "Changed by another viewer";
  await fs.writeFile(file, JSON.stringify(external));
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Keep this unsaved edit after the conflict.");
  await page.getByRole("button", { name: "Save dataset", exact: true }).click();
  await expect(page.getByText("The dataset changed on disk", { exact: false })).toBeVisible();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue(
    "Keep this unsaved edit after the conflict.",
  );
  expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual(external);
});

test("abandons edits across tasks, clears history and unapplied fields, and stays discarded after reload", async ({
  page,
}, info) => {
  const file = info.outputPath("abandon.json");
  const original = [...demo(), ...demo()];
  original[1].dataset_task.task_id = "second-task";
  original[1].dataset_task.title = "Second task";
  const content = JSON.stringify(original);
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(file, content);
  await page.goto("/");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await selectNativeDataset(page, file);
  await expect(
    page.getByRole("region", { name: "Dataset file" }).getByText(path.basename(file), { exact: true }),
  ).toBeVisible();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("First task pending edit.");
  await page.getByRole("button", { name: "Move step 3 up" }).click();
  await page.getByRole("textbox", { name: "Task", exact: true }).click();
  await page.getByRole("option", { name: "2. Second task", exact: true }).click();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Second task pending edit.");
  page.once("dialog", (dialog) => dialog.accept());
  await page.reload();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue("Second task pending edit.");
  await editInspector(page);
  await page.getByLabel("Step name", { exact: true }).fill("Pending step name");
  await page.getByRole("button", { name: "Move step 3 up" }).click();
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await expect(page.getByRole("button", { name: "Undo", exact: true })).toBeEnabled();
  await expect(page.getByRole("button", { name: "Redo", exact: true })).toBeEnabled();
  await editInspector(page);
  await page.getByLabel("Checks JSON", { exact: true }).fill("[]");
  await page.getByRole("toolbar", { name: "Dataset actions" }).getByRole("button", { name: "Abandon all changes", exact: true }).click();
  const confirmation = page.getByRole("dialog", { name: "Abandon all changes?" });
  await confirmation.getByRole("button", { name: "Keep editing" }).click();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue("Second task pending edit.");
  await page.getByRole("toolbar", { name: "Dataset actions" }).getByRole("button", { name: "Abandon all changes", exact: true }).click();
  await confirmation.getByRole("button", { name: "Abandon all changes", exact: true }).click();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue(
    original[1].dataset_task.steps[0].workload.user_turns[0],
  );
  await editInspector(page);
  await expect(page.getByLabel("Checks JSON", { exact: true })).not.toHaveValue("[]");
  await expect(page.getByRole("button", { name: "Undo", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Redo", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Save dataset", exact: true })).toBeDisabled();
  await page.getByRole("textbox", { name: "Task", exact: true }).click();
  await page.getByRole("option", { name: "1. The Atlas launch", exact: true }).click();
  await expect(page.locator(".step-select").nth(1)).toContainText(original[0].dataset_task.steps[1].name);
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue(
    original[0].dataset_task.steps[0].workload.user_turns[0],
  );
  // Draft persistence is debounced; wait for the restored rows before inspecting storage.
  await expect
    .poll(() => page.evaluate(() => JSON.parse(sessionStorage.getItem("dataset-viewer-draft")!).rows))
    .toEqual(original);
  const recovered = await page.evaluate(() => JSON.parse(sessionStorage.getItem("dataset-viewer-draft")!));
  expect(recovered.rows).toEqual(original);
  expect(JSON.stringify(recovered.rows)).toBe(recovered.baseline);
  await page.reload();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue(
    original[0].dataset_task.steps[0].workload.user_turns[0],
  );
  expect(await fs.readFile(file, "utf8")).toBe(content);
});

test("abandons to the most recently saved version and clears unapplied fields without row edits", async ({
  page,
}, info) => {
  const file = info.outputPath("saved-before-abandon.json");
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(file, JSON.stringify(demo()));
  await page.goto("/");
  await page.getByRole("button", { name: "Open dataset", exact: true }).click();
  await selectNativeDataset(page, file);
  await expect(
    page.getByRole("region", { name: "Dataset file" }).getByText(path.basename(file), { exact: true }),
  ).toBeVisible();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("An instruction that is saved.");
  await page.getByRole("button", { name: "Save dataset", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible({ timeout: 20000 });
  const saved = await fs.readFile(file, "utf8");
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Abandon this later edit.");
  await page.getByRole("toolbar", { name: "Dataset actions" }).getByRole("button", { name: "Abandon all changes", exact: true }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Abandon all changes", exact: true }).click();
  await editInspector(page);
  await expect(page.getByLabel("Instruction", { exact: true })).toHaveValue("An instruction that is saved.");
  await editInspector(page);
  await page.getByLabel("Checks JSON", { exact: true }).fill("[]");
  await page.getByRole("toolbar", { name: "Dataset actions" }).getByRole("button", { name: "Abandon all changes", exact: true }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Abandon all changes", exact: true }).click();
  await editInspector(page);
  await expect(page.getByLabel("Checks JSON", { exact: true })).not.toHaveValue("[]");
  expect(await fs.readFile(file, "utf8")).toBe(saved);
});

test("switches datasets with different server schemas without reconfiguring the viewer", async ({
  page,
}, info) => {
  const files = [info.outputPath("greenhouse.json"), info.outputPath("fake-counters.json")];
  const seed = JSON.parse(
    await fs.readFile(new URL("../../../tests/fixtures/greenhouse.json", import.meta.url), "utf8"),
  )[0].tool_state.greenhouse;
  const first = demo();
  first[0].tool_state = { "first-instance": seed };
  const second = demo();
  second[0].tool_state = { "second-instance": { counters: [{ id: 1, count: 11 }] } };
  await fs.mkdir(path.dirname(files[0]), { recursive: true });
  await fs.writeFile(files[0], JSON.stringify(first));
  await fs.writeFile(files[1], JSON.stringify(second));
  await page.goto("/");
  for (const [index, name] of ["first-instance", "second-instance"].entries()) {
    await page.getByRole("button", { name: "Open dataset", exact: true }).click();
    await selectNativeDataset(page, files[index]);
    await expect(
      page
        .getByRole("region", { name: "Dataset file" })
        .getByText(path.basename(files[index]), { exact: true }),
    ).toBeVisible();
    await page.getByRole("tab", { name: "Task environment" }).click();
    await expect(page.getByRole("checkbox", { name, exact: true })).toBeChecked();
    await page.getByRole("button", { name: "Edit initial state", exact: true }).click();
    const seed = JSON.parse(await page.getByLabel(`${name} initial state`, { exact: true }).inputValue());
    expect(seed).toEqual((index ? second : first)[0].tool_state![name]);
    const schema = JSON.parse(
      (await page.locator("details").filter({ hasText: "State JSON schema" }).locator("pre").textContent())!,
    );
    expect(Object.keys(schema.properties).sort()).toEqual(Object.keys(seed).sort());
  }
  await expect(page.getByRole("checkbox", { name: "first-instance", exact: true })).toHaveCount(0);
  await page.getByRole("tab", { name: "Fact flow" }).click();
  await editInspector(page);
  await page.getByLabel("Instruction", { exact: true }).fill("Use the existing fake counters.");
  await page.getByRole("button", { name: "Save dataset", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible({ timeout: 20000 });
  const saved = JSON.parse(await fs.readFile(files[1], "utf8"));
  expect(saved[0].tool_state).toEqual(second[0].tool_state);
  expect(saved[0].dataset_task.steps[0].workload.user_turns).toEqual(["Use the existing fake counters."]);
  expect(JSON.parse(await fs.readFile(files[0], "utf8"))).toEqual(first);
});

test("discards unapplied checks when switching tasks with matching step IDs and checks", async ({ page }) => {
  const rows = [...demo(), ...demo()];
  rows[1].dataset_task.task_id = "second-task";
  rows[1].dataset_task.title = "Second task";
  await page.goto("/");
  await page.locator('input[type="file"]:not([webkitdirectory])').setInputFiles({
    name: "two-tasks.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(rows)),
  });
  await editInspector(page);
  const checks = page.getByLabel("Checks JSON", { exact: true });
  const savedChecks = await checks.inputValue();
  const pending = JSON.parse(savedChecks);
  pending[0].description = "Unapplied checks from the first task";
  await checks.fill(JSON.stringify(pending));
  await page.getByRole("textbox", { name: "Task", exact: true }).click();
  await page.getByRole("option", { name: "2. Second task", exact: true }).click();
  await expect.poll(async () => JSON.parse(await checks.inputValue())).toEqual(JSON.parse(savedChecks));
  await page.getByRole("button", { name: "Apply checks JSON", exact: true }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON" }).click();
  const saved = JSON.parse(await fs.readFile((await (await download).path())!, "utf8"));
  expect(saved[1].verifier.steps[0].checks).toEqual(rows[1].verifier!.steps[0].checks);
  await page.getByRole("textbox", { name: "Task", exact: true }).click();
  await page.getByRole("option", { name: "1. The Atlas launch", exact: true }).click();
  await expect.poll(async () => JSON.parse(await checks.inputValue())).toEqual(JSON.parse(savedChecks));
});

browserWorkflowTests();

test("can abandon unapplied initial-state edits without changing dataset values", async ({ page }) => {
  await page.route("**/api/catalog", (route) => route.fulfill({ json: {
    servers: [{ name: "fake-documents", tools: [], seed_schema: {} }],
    active_servers: ["fake-documents"], domain: "fake-documents",
  } }));
  await page.goto("/");
  const toolbar = page.getByRole("toolbar", { name: "Dataset actions", exact: true });
  const abandon = toolbar.getByRole("button", { name: "Abandon all changes", exact: true });
  await expect(abandon).toBeDisabled();
  await page.getByRole("tab", { name: "Task environment", exact: true }).click();
  await page.getByRole("button", { name: "Edit initial state", exact: true }).click();
  const state = page.getByLabel("fake-documents initial state", { exact: true });
  const initial = await state.inputValue();
  await expect(abandon).toBeDisabled();
  await state.fill('{"note":"Unapplied state"}');
  await expect(abandon).toBeEnabled();
  await expect(toolbar.getByRole("button", { name: "Save dataset", exact: true })).toBeDisabled();
  await state.fill(initial);
  await expect(abandon).toBeDisabled();
  await state.fill('{"note":"Unapplied state"}');
  await abandon.click();
  await page.getByRole("dialog", { name: "Abandon all changes?", exact: true }).getByRole("button", { name: "Abandon all changes", exact: true }).click();
  await expect(abandon).toBeDisabled();
  await page.getByRole("button", { name: "Edit initial state", exact: true }).click();
  await expect(state).toHaveValue(initial);
});
