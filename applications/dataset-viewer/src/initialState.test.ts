/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { initialStateTable } from "./initialState";

it("includes fields from every record while preserving nulls, false, and nested values", () => {
  const rows = [
    { id: "a", active: false },
    { id: "b", note: null, tags: ["internal"], metadata: { owner: "Maya" } },
  ];
  const table = initialStateTable(rows);
  expect(table.columns).toEqual(["id", "active", "note", "tags", "metadata"]);
  expect(table.rows).toEqual(rows);
  expect(Object.hasOwn(table.rows[0], "note")).toBe(false);
});

it("preserves keyed records separately from their own key fields", () => {
  expect(initialStateTable({ externalKey: { key: "stored value", name: "Maya" } })).toEqual({
    columns: ["key", "name"],
    rows: [{ key: "stored value", name: "Maya" }],
    keys: ["externalKey"],
  });
});

it("shows settings objects and mixed arrays without discarding non-tabular data", () => {
  const settings = { enabled: false, nested: { retries: 3 } };
  expect(initialStateTable(settings).rows).toEqual([settings]);
  expect(initialStateTable(["text", null, { id: 1 }]).rows).toEqual([
    { value: "text" },
    { value: null },
    { value: { id: 1 } },
  ]);
  expect(initialStateTable(null).rows).toEqual([{ value: null }]);
  expect(initialStateTable([])).toMatchObject({ columns: [], rows: [] });
});
