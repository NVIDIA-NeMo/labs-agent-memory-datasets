/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import {
  addStep,
  change,
  changedRows,
  connect,
  decode,
  draftSchema,
  problems,
  removeStep,
  reorder,
  setEnvironmentServers,
  type Row,
} from "./model";
import { demo } from "./demo";

const draft = draftSchema.parse({
  name: "Verify the plan",
  instruction: "Verify the plan using our earlier decisions.",
  summary: "Use the earlier plan.",
  key_details: ["Confirm the remembered owner."],
  checks: demo()[0].verifier!.steps[0].checks,
});
describe("dataset transactions", () => {
  it("synchronizes facts, briefs, and probes without losing row or evaluator metadata", () => {
    const row = demo()[0];
    row.custom_metadata = { seed: 10 };
    row.verifier!.steps[0].memory_probes[0].evaluator = { type: "llm", criteria: "Custom criterion" };
    const next = change(row, (r) => {
      r.blueprint.dependencies[0].fact = "Launch on Friday.";
    });
    expect(next.verifier!.steps[0].memory_probes[0]).toMatchObject({
      description: "Launch on Friday.",
      evaluator: { criteria: "Custom criterion" },
    });
    expect(next.custom_metadata).toEqual(row.custom_metadata);
    expect(row.blueprint.dependencies[0].fact).toContain("Thursday");
    expect(decode(JSON.parse(JSON.stringify(next)))).toEqual([next]);
  });
  it("preserves paraphrased probes during unrelated edits and updates only changed facts", () => {
    const row = demo()[0];
    row.verifier!.steps.forEach((step) => {
      step.memory_probes.forEach((probe) => {
        probe.description = `Paraphrase: ${probe.description}`;
      });
    });
    const edited = change(row, (r) => {
      r.dataset_task.steps[0].name = "Renamed step";
      r.dataset_task.steps[0].workload.user_turns = ["An updated instruction."];
      r.tool_state = {};
    });
    expect(edited.verifier).toEqual(row.verifier);
    const fact = edited.blueprint.dependencies[0];
    const updated = change(edited, (r) => {
      r.blueprint.dependencies[0].fact = "Launch on Friday.";
    });
    updated.verifier!.steps.forEach((step, i) => {
      step.memory_probes.forEach((probe, j) => {
        if (probe.probe_id === fact.dependency_id) {
          expect(probe.description).toBe("Launch on Friday.");
        } else {
          expect(probe).toEqual(edited.verifier!.steps[i].memory_probes[j]);
        }
      });
    });
    expect(problems(updated)).toEqual([]);
  });
  it("adds and removes one reader while retaining the other readers of a shared fact", () => {
    const row = connect(demo()[0], 1, 4, "dep-timing", "");
    expect(row.verifier!.steps[3].memory_probes).toContainEqual({
      probe_id: "dep-timing",
      expected_in: "read",
      description: row.blueprint.dependencies[0].fact,
    });
    const next = change(row, (r) => {
      r.blueprint.dependencies[0].read_in_step_indices = [2, 3];
    });
    expect(next.verifier!.steps[3].memory_probes.map((p) => p.probe_id)).not.toContain("dep-timing");
    expect(next.verifier!.steps[2].memory_probes.map((p) => p.probe_id)).toContain("dep-timing");
    expect(() => connect(next, 4, 1, null, "Backwards")).toThrow("earlier");
  });
  it("reorders by identity, preserves step metadata, and updates indices, briefs, and verifiers", () => {
    const row = demo()[0];
    row.dataset_task.steps[1].start_timestamp = "2026-10-15T13:00:00Z";
    row.dataset_task.steps[2].start_timestamp = "2026-10-16T13:00:00Z";
    const next = reorder(row, ["step-1", "step-3", "step-2", "step-4"]);
    expect(next.blueprint.dependencies[2].written_in_step_index).toBe(3);
    expect(next.dataset_task.steps[1]).toEqual(row.dataset_task.steps[2]);
    expect(next.dataset_task.steps[2]).toEqual(row.dataset_task.steps[1]);
    expect(next.verifier!.steps[1].step_id).toBe("step-3");
    expect(problems(next)).toEqual([]);
    expect(() => reorder(row, ["step-2", "step-1", "step-3", "step-4"])).toThrow("before");
  });
  it("inserts a complete step with stable IDs, checks, and probes", () => {
    const original = demo()[0];
    const row = addStep(original, 1, draft, ["dep-owner"]);
    const inserted = row.dataset_task.steps[1];
    expect(row.dataset_task.steps).toHaveLength(5);
    expect(row.n_task_steps).toBe(5);
    expect(inserted.name).toBe(draft.name);
    expect(inserted.workload.user_turns).toEqual([draft.instruction]);
    expect(row.blueprint.step_briefs[1]).toEqual({
      summary: draft.summary,
      key_details: draft.key_details,
      read_dependency_ids: ["dep-owner"],
      write_dependency_ids: [],
    });
    expect(row.verifier!.steps[1]).toEqual({
      step_id: inserted.step_id,
      checks: draft.checks,
      memory_probes: [
        {
          probe_id: "dep-owner",
          expected_in: "read",
          description: original.blueprint.dependencies.find((fact) => fact.dependency_id === "dep-owner")!.fact,
        },
      ],
      oracle: null,
    });
    expect(original.dataset_task.steps.map((step) => step.step_id)).not.toContain(inserted.step_id);
    expect(original.dataset_task.steps.map((step) => step.workload.workload_id)).not.toContain(
      inserted.workload.workload_id,
    );
    expect(row.dataset_task.steps.filter((step) => step.step_id !== inserted.step_id)).toEqual(
      original.dataset_task.steps,
    );
    expect(problems(row)).toEqual([]);
    expect(() => addStep(row, 1, draft, ["dep-canary"])).toThrow("before");
  });
  it("removes writers and their facts without leaving orphan probes or references", () => {
    const row = removeStep(demo()[0], "step-2");
    expect(row.n_task_steps).toBe(3);
    expect(row.blueprint.dependencies.map((d) => d.dependency_id)).not.toContain("dep-canary");
    expect(row.verifier!.steps.map((s) => s.step_id)).toEqual(["step-1", "step-3", "step-4"]);
    expect(row.verifier!.steps[2].memory_probes.map((p) => p.probe_id)).toEqual(["dep-owner"]);
    expect(problems(row)).toEqual([]);
  });
  it("reports disconnected readers and disabled tools instead of silently discarding references", () => {
    const row = demo()[0];
    row.blueprint.dependencies[0].read_in_step_indices = [];
    row.dataset_task.environment = { mcp_servers: [] };
    row.verifier!.steps[0].oracle = { calls: [{ server: "notes", tool: "add" }] };
    expect(problems(row).join("\n")).toContain("Invalid fact");
    expect(problems(row).join("\n")).toContain("disabled tool");
  });
  it("accepts paraphrased probes while requiring each fact's probe ID and read/write role", () => {
    const row = demo()[0];
    row.verifier!.steps[0].memory_probes[0].description = "A paraphrase of the agreed launch date.";
    expect(problems(row)).toEqual([]);
    row.verifier!.steps[0].memory_probes[0].expected_in = "read";
    expect(problems(row)).toContain("Step 1: write memory probe for dep-timing is missing.");
  });
});

/** Add an unknown key to every object, as newer generator versions or other tools might. */
function withUnknownKeys<T>(value: T): T {
  if (Array.isArray(value)) return value.map(withUnknownKeys) as T;
  if (value && typeof value === "object")
    return {
      ...Object.fromEntries(Object.entries(value).map(([k, v]) => [k, withUnknownKeys(v)])),
      x_unknown: "kept",
    } as T;
  return value;
}
const fixture = (): Row[] => {
  const rows = withUnknownKeys(JSON.parse(JSON.stringify(demo())) as Row[]);
  rows[0].dataset_task.environment = withUnknownKeys({
    mcp_servers: [{ name: "music" }, { name: "fake-documents", tools: ["search"] }],
  });
  rows[0].tool_state = { music: withUnknownKeys({ tracks: [] }) };
  return rows;
};
describe("data fidelity", () => {
  it("preserves extra environment and retained server settings when selections change", () => {
    const row = fixture()[0];
    const original = structuredClone(row);
    const next = setEnvironmentServers(row, { music: ["search"], new_server: null });
    expect(next.dataset_task.environment).toEqual({
      x_unknown: "kept",
      mcp_servers: [
        { name: "music", tools: ["search"], x_unknown: "kept" },
        { name: "new_server", tools: null },
      ],
    });
    expect(setEnvironmentServers(next, { music: null }).dataset_task.environment).toEqual({
      x_unknown: "kept",
      mcp_servers: [{ name: "music", tools: null, x_unknown: "kept" }],
    });
    expect(next.tool_state).toEqual(row.tool_state);
    expect(row).toEqual(original);
  });
  it("creates server selections when the task has no explicit environment", () => {
    const row = demo()[0];
    delete row.dataset_task.environment;
    expect(setEnvironmentServers(row, { music: [] }).dataset_task.environment).toEqual({
      mcp_servers: [{ name: "music", tools: [] }],
    });
  });
  it("decodes without adding, removing, or rewriting any key at any depth", () => {
    const input = fixture();
    expect(decode(JSON.parse(JSON.stringify(input)))).toEqual(input);
  });
  it("leaves absent environment tool selections absent instead of defaulting them", () => {
    const row = fixture()[0];
    const [music] = decode([row])[0].dataset_task.environment!.mcp_servers;
    expect("tools" in music).toBe(false);
  });
  it("keeps metadata on the same steps and facts after graph edits", () => {
    const row = fixture()[0];
    row.dataset_task.steps.forEach((step) => {
      step.x_unknown = { owner: step.step_id };
    });
    row.blueprint.dependencies.forEach((fact) => {
      fact.x_unknown = { owner: fact.dependency_id };
    });
    row.blueprint.step_briefs.forEach((brief, index) => {
      brief.x_unknown = { owner: row.dataset_task.steps[index].step_id };
    });
    const edited = [
      change(row, () => {}),
      change(row, (r) => (r.dataset_task.steps[0].name = "Renamed")),
      connect(row, 1, 3, row.blueprint.dependencies[0].dependency_id, ""),
      reorder(row, ["step-1", "step-3", "step-2", "step-4"]),
    ];
    for (const next of edited) {
      expect(next.dataset_task.x_unknown).toEqual(row.dataset_task.x_unknown);
      expect(next.dataset_task.environment).toEqual(row.dataset_task.environment);
      expect(next.tool_state).toEqual(row.tool_state);
      next.dataset_task.steps.forEach((step, index) => {
        expect(step.x_unknown).toEqual({ owner: step.step_id });
        expect(next.blueprint.step_briefs[index].x_unknown).toEqual({ owner: step.step_id });
      });
      expect(
        next.blueprint.dependencies.map((fact) => ({ id: fact.dependency_id, metadata: fact.x_unknown })),
      ).toEqual(
        row.blueprint.dependencies.map((fact) => ({ id: fact.dependency_id, metadata: fact.x_unknown })),
      );
    }
    const removed = removeStep(row, "step-4");
    expect(removed.dataset_task.steps.map((step) => step.x_unknown)).toEqual([
      { owner: "step-1" },
      { owner: "step-2" },
      { owner: "step-3" },
    ]);
    expect(
      removed.blueprint.dependencies.map((fact) => ({ id: fact.dependency_id, metadata: fact.x_unknown })),
    ).toEqual([
      { id: "dep-timing", metadata: { owner: "dep-timing" } },
      { id: "dep-owner", metadata: { owner: "dep-owner" } },
    ]);
  });
  it("changes only the edited field when nothing else is touched", () => {
    const row = fixture()[0];
    const next = change(row, (r) => {
      r.dataset_task.steps[1].name = "Renamed once";
    });
    const expected = structuredClone(row);
    expected.dataset_task.steps[1].name = "Renamed once";
    expect(next).toEqual(expected);
  });
  it("reports exactly the tasks that differ from the opened dataset", () => {
    const original = [...demo(), ...demo()];
    const rows = structuredClone(original);
    expect(changedRows(rows, original)).toEqual([]);
    rows[1].dataset_task.title = "Edited";
    expect(changedRows(rows, original)).toEqual([1]);
  });
});
