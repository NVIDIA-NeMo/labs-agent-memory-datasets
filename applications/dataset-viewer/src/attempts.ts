/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { RecordRow } from "./generation";

export function attemptCount(attempts: unknown): number | null {
  return typeof attempts === "number" && Number.isSafeInteger(attempts) && attempts >= 1 ? attempts : null;
}

export function rowAttempts(row: RecordRow) {
  return Object.entries(row).flatMap(([key, attempts]) =>
    key.endsWith("__attempts")
      ? [{ column: key.slice(0, -"__attempts".length), attempts: attemptCount(attempts) }]
      : [],
  );
}

export interface AttemptColumn {
  column: string;
  row_count: number;
  recorded_count: number;
  total_attempts: number;
  average_attempts: number | null;
}

/** Summarize only loaded rows when a run has no persisted attempt report. */
export function summarizeAttempts(rows: RecordRow[]): AttemptColumn[] {
  const columns = new Map<string, AttemptColumn>();
  for (const row of rows) {
    for (const { column, attempts } of rowAttempts(row)) {
      const metric = columns.get(column) ?? {
        column,
        row_count: 0,
        recorded_count: 0,
        total_attempts: 0,
        average_attempts: null,
      };
      metric.row_count++;
      if (attempts !== null) {
        metric.recorded_count++;
        metric.total_attempts += attempts;
        metric.average_attempts = metric.total_attempts / metric.recorded_count;
      }
      columns.set(column, metric);
    }
  }
  return [...columns.values()];
}
