/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { RecordRow } from "./generation";

const isRecord = (value: unknown): value is RecordRow =>
  value !== null && typeof value === "object" && !Array.isArray(value);

/** Preserve map keys, heterogeneous columns, and non-tabular values without changing the seed. */
export function initialStateTable(value: unknown): { columns: string[]; rows: RecordRow[]; keys?: string[] } {
  let rows: RecordRow[];
  let keys: string[] | undefined;
  if (Array.isArray(value)) rows = value.every(isRecord) ? value : value.map((item) => ({ value: item }));
  else if (isRecord(value)) {
    const entries = Object.entries(value);
    if (entries.length && entries.every(([, item]) => isRecord(item))) {
      keys = entries.map(([key]) => key);
      rows = entries.map(([, item]) => item as RecordRow);
    } else rows = [value];
  } else rows = [{ value }];
  return { columns: [...new Set(rows.flatMap((row) => Object.keys(row)))], rows, keys };
}
