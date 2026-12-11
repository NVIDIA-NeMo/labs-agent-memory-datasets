/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, describe, expect, it, vi } from "vitest";
import { demo } from "./demo";
import { readDraft, reconcileDraft, writeDraft, type CachedDraft } from "./draftCache";

afterEach(() => vi.unstubAllGlobals());
it("recovers pending instructions and their original source snapshot across reloads", () => {
  const values = new Map<string, string>();
  vi.stubGlobal("sessionStorage", {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
  });
  const original = demo();
  const rows = demo();
  rows[0].dataset_task.steps[0].workload.user_turns = ["Pending instruction."];
  const draft = {
    rows,
    original,
    baseline: JSON.stringify(original),
    label: "existing.json",
    mounted: false,
    revision: "",
    taskIndex: 0,
    selected: null,
    sourcePath: "",
  };
  writeDraft(draft);
  expect(readDraft()).toEqual(draft);
});
it("tolerates unavailable storage", () => {
  vi.stubGlobal("sessionStorage", {
    getItem: () => {
      throw Error("Unavailable");
    },
    setItem: () => {
      throw Error("Quota");
    },
  });
  expect(readDraft()).toBeNull();
  expect(
    writeDraft({
      rows: demo(),
      original: demo(),
      baseline: "",
      label: "example",
      mounted: false,
      revision: "",
      taskIndex: 0,
      selected: null,
    }),
  ).toBe(false);
});
describe("draft recovery against the mounted dataset", () => {
  const make = (sourcePath: string, edited: boolean): CachedDraft => {
    const rows = demo();
    const baseline = JSON.stringify(rows);
    if (edited) rows[0].dataset_task.title = "Pending";
    return {
      rows,
      original: demo(),
      baseline,
      label: "x",
      mounted: true,
      revision: "",
      taskIndex: 0,
      selected: null,
      sourcePath,
    };
  };
  it("keeps pending edits for the mounted file", () => {
    expect(reconcileDraft(make("/a.json", true), "/a.json")).toBe("keep");
  });
  it("reloads the mounted dataset over a clean draft of the same file", () => {
    expect(reconcileDraft(make("/a.json", false), "/a.json")).toBe("load");
  });
  it("loads the mounted dataset over a clean draft of another file", () => {
    expect(reconcileDraft(make("/old.json", false), "/new.json")).toBe("load");
    expect(reconcileDraft(make("", false), "/new.json")).toBe("load");
  });
  it("never discards pending edits for another file, and reports the mismatch", () => {
    expect(reconcileDraft(make("/old.json", true), "/new.json")).toBe("mismatch");
  });
});
