/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it } from "vitest";
import { attemptCount, rowAttempts, summarizeAttempts } from "./attempts";

it("reads recorded attempts without inferring counts from traces", () => {
  expect(rowAttempts({ tool_state__attempts: 3, tool_state__crm__trace: [] })).toEqual([
    { column: "tool_state", attempts: 3 },
  ]);
  expect(rowAttempts({ tool_state__crm__trace: [] })).toEqual([]);
  expect(attemptCount(1)).toBe(1);
  for (const invalid of [0, -1, 1.5, NaN, Infinity, null, undefined, true, "3"]) {
    expect(attemptCount(invalid)).toBeNull();
  }
});

it("averages each column over its recorded rows and reports missing coverage", () => {
  expect(
    summarizeAttempts([
      { a__attempts: 1, b__attempts: null, c__attempts: 1 },
      { a__attempts: 5, b__attempts: 0 },
      { a__attempts: null, b__attempts: false },
      { a__attempts: 0 },
      {},
    ]),
  ).toEqual([
    { column: "a", row_count: 4, recorded_count: 2, total_attempts: 6, average_attempts: 3 },
    { column: "b", row_count: 3, recorded_count: 0, total_attempts: 0, average_attempts: null },
    { column: "c", row_count: 1, recorded_count: 1, total_attempts: 1, average_attempts: 1 },
  ]);
});
