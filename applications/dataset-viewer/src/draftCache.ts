/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { decode, type Row } from "./model";
import type { Selection } from "./Graph";

export interface CachedDraft {
  readOnlySource?: boolean;
  rows: Row[];
  original: unknown;
  baseline: string;
  label: string;
  mounted: boolean;
  revision: string;
  taskIndex: number;
  selected: Selection | null;
  sourceId?: string;
  sourcePath?: string;
}

export function readDraft(): CachedDraft | null {
  try {
    const value: CachedDraft = JSON.parse(sessionStorage.getItem("dataset-viewer-draft") ?? "null");
    if (!value || typeof value.baseline !== "string" || typeof value.label !== "string") return null;
    value.rows = decode(value.rows);
    decode(value.original);
    decode(JSON.parse(value.baseline));
    if (!Number.isInteger(value.taskIndex) || !value.rows[value.taskIndex]) return null;
    return value;
  } catch {
    return null;
  }
}

/** Returns false when the draft could not be stored; editing and saving must continue regardless. */
export function writeDraft(draft: CachedDraft): boolean {
  try {
    sessionStorage.setItem("dataset-viewer-draft", JSON.stringify(draft));
    return true;
  } catch {
    return false;
  }
}

/**
 * Decide how a cached draft relates to the dataset the server mounted.
 * Clean drafts yield to fresh server data; pending edits are always preserved.
 */
export function reconcileDraft(draft: CachedDraft, mountedPath: string): "keep" | "load" | "mismatch" {
  const dirty = draft.baseline !== JSON.stringify(draft.rows);
  if (!dirty) return "load";
  if (draft.sourcePath === mountedPath) return "keep";
  return "mismatch";
}
