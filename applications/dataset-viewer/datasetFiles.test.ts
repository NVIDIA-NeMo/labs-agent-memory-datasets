/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { DatasetConflict, DatasetFiles, serialize } from "./datasetFiles";
import { demo } from "./src/demo";
import type { Row } from "./src/model";

const temporary: string[] = [];
afterEach(async () => {
  await Promise.all(temporary.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true })));
});
async function setup() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "dataset-files-"));
  temporary.push(root);
  return { root, files: new DatasetFiles(root) };
}

describe("existing dataset files", () => {
  it.each(["array", "object", "envelope"])(
    "mutates the same %s file, preserves its mode, and supports repeated saves",
    async (shape) => {
      const { root, files } = await setup();
      const pack = (rows: Row[]) =>
        shape === "array" ? rows : shape === "object" ? rows[0] : { rows, metadata: { keep: true } };
      const original = pack(demo());
      const file = path.join(root, "existing.json");
      await fs.writeFile(file, JSON.stringify(original), { mode: 0o640 });
      const source = await files.open("existing.json", original);
      const rows = demo();
      const changed = pack(rows);
      rows[0].dataset_task.steps[0].workload.user_turns = ["First saved edit."];
      const saved = await files.save(source.sourceId, source.revision, changed);
      rows[0].dataset_task.steps[0].workload.user_turns = ["Second saved edit."];
      await files.save(source.sourceId, saved.revision, changed);
      expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual(changed);
      expect((await fs.stat(file)).mode & 0o777).toBe(0o640);
      expect(await fs.readdir(root)).toEqual(["existing.json"]);
    },
  );
  it("rejects the wrong original, external changes, and unissued handles without writing", async () => {
    const { root, files } = await setup();
    const original = demo();
    const other = demo();
    other[0].dataset_task.title = "Different task";
    const file = path.join(root, "existing.json");
    await fs.writeFile(file, JSON.stringify(original));
    await expect(files.open("existing.json", other)).rejects.toThrow(DatasetConflict);
    const source = await files.open(file, original);
    await fs.writeFile(file, JSON.stringify(other));
    await expect(files.save(source.sourceId, source.revision, original)).rejects.toThrow(DatasetConflict);
    await expect(files.save("unissued", source.revision, original)).rejects.toThrow("Reconnect");
    expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual(other);
  });
  it("keeps handles independent when multiple datasets are open", async () => {
    const { root, files } = await setup();
    const original = demo();
    for (const name of ["a.json", "b.json"])
      await fs.writeFile(path.join(root, name), JSON.stringify(original));
    const a = await files.open("a.json");
    await files.open("b.json");
    const changed = demo();
    changed[0].dataset_task.title = "Edit A only";
    await files.save(a.sourceId, a.revision, changed);
    expect(JSON.parse(await fs.readFile(path.join(root, "a.json"), "utf8"))).toEqual(changed);
    expect(JSON.parse(await fs.readFile(path.join(root, "b.json"), "utf8"))).toEqual(original);
  });
  it("opens run directories and discovers datasets without traversing symlinks", async () => {
    const { root, files } = await setup();
    const run = path.join(root, "artifacts", "run");
    const dataset = path.join(run, "dataset");
    await fs.mkdir(dataset, { recursive: true });
    await fs.writeFile(path.join(dataset, "output.json"), JSON.stringify(demo()));
    await fs.symlink(run, path.join(root, "artifacts", "alias"));
    expect((await files.list()).paths).toEqual(["artifacts/run/dataset/output.json"]);
    expect((await files.open("artifacts/run")).path).toBe(
      await fs.realpath(path.join(dataset, "output.json")),
    );
    expect((await files.open(dataset)).mounted).toBe(true);
  });
  it("restricts UI-selected files to the workspace while retaining explicitly mounted files", async () => {
    const { root } = await setup();
    const workspace = path.join(root, "workspace");
    await fs.mkdir(workspace);
    const file = path.join(root, "outside.json");
    await fs.writeFile(file, JSON.stringify(demo()));
    const files = new DatasetFiles(workspace);
    await expect(files.open(file)).rejects.toThrow("inside this workspace");
    await fs.symlink(file, path.join(workspace, "link.json"));
    await expect(files.open("link.json")).rejects.toThrow("symlink");
    const mounted = new DatasetFiles(workspace, file);
    await mounted.initial();
    expect((await mounted.open(file)).mounted).toBe(true);
  });
  describe("data fidelity", () => {
    it("reports reformatting for Python-style files, preserves values, and is silent for canonical files", async () => {
      const { root, files } = await setup();
      const rows = demo();
      rows[0].dataset_task.title = "Caf\u00e9 launch";
      const ascii = JSON.stringify(rows, null, 4).replace("é", "\\u00e9");
      await fs.writeFile(path.join(root, "py.json"), ascii);
      await fs.writeFile(path.join(root, "canonical.json"), serialize(rows));
      const py = await files.open("py.json");
      expect(py.reformats).toBe(true);
      expect((await files.open("canonical.json")).reformats).toBe(false);
      await files.save(py.sourceId, py.revision, py.data);
      expect(JSON.parse(await fs.readFile(path.join(root, "py.json"), "utf8"))).toEqual(rows);
    });
    it("rejects non-finite numbers instead of writing null, leaving the file untouched", async () => {
      const { root, files } = await setup();
      const rows = demo();
      const file = path.join(root, "data.json");
      await fs.writeFile(file, JSON.stringify(rows));
      const source = await files.open("data.json", rows);
      const broken = structuredClone(rows);
      broken[0].blueprint.dependencies[0].written_in_step_index = Number.NaN;
      await expect(files.save(source.sourceId, source.revision, broken)).rejects.toThrow("non-finite");
      expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual(rows);
      expect(await fs.readdir(root)).toEqual(["data.json"]);
    });
    it("round-trips unknown keys and unrelated fields when one field is edited", async () => {
      const { root, files } = await setup();
      const original = {
        rows: demo().map((row) => ({
          ...row,
          extra_row_field: { nested: [1, 2.5, "x", null, true] },
          dataset_task: {
            ...row.dataset_task,
            environment: { mcp_servers: [{ name: "music", future_option: 3 }], future: true },
          },
        })),
        run_metadata: { seed: 7, note: "retained" },
      };
      const file = path.join(root, "data.json");
      await fs.writeFile(file, JSON.stringify(original));
      const source = await files.open("data.json", original);
      const edited = structuredClone(original);
      edited.rows[0].dataset_task.steps[0].name = "Only this changed";
      await files.save(source.sourceId, source.revision, edited);
      const expected = structuredClone(original);
      expected.rows[0].dataset_task.steps[0].name = "Only this changed";
      expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual(expected);
      expect(await fs.readFile(file, "utf8")).toBe(serialize(expected));
    });
  });
});
