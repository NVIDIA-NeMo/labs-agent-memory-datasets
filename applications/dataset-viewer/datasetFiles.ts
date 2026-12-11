/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { isDeepStrictEqual } from "node:util";
import { decode } from "./src/model";

const hash = (text: string) => createHash("sha256").update(text).digest("hex");
export class DatasetConflict extends Error {}
const CHANGED_ON_DISK =
  "The dataset changed on disk. Your edits are still in the viewer; reopen the source to review the conflict.";

/** Serialize exactly what save() writes; refuses values JSON would silently turn into null. */
export function serialize(data: unknown): string {
  return (
    JSON.stringify(
      data,
      (_key, value) => {
        if (typeof value === "number" && !Number.isFinite(value))
          throw Error("Dataset contains a non-finite number, which JSON cannot store.");
        return value;
      },
      2,
    ) + "\n"
  );
}

/** Issue handles for existing datasets; save requests cannot choose arbitrary output paths. */
export class DatasetFiles {
  private sources = new Map<string, string>();
  private saving = false;
  constructor(
    private root: string,
    private initialPath?: string,
  ) {}

  async initial() {
    return this.initialPath ? this.open(this.initialPath, undefined, true) : { mounted: false as const };
  }

  async list() {
    const files: string[] = [];
    const walk = async (directory: string, depth: number): Promise<void> => {
      if (!depth || files.length >= 500) return;
      const entries = await fs.readdir(directory, { withFileTypes: true }).catch(() => []);
      if (
        entries.some(
          (e) =>
            e.name === "metrics.json" || e.name === "workflow-metadata.json" || e.name.startsWith("stage-"),
        )
      )
        files.push(path.relative(this.root, directory));
      for (const entry of entries) {
        if (entry.name.startsWith(".") || /^(stage-|snapshots$|node_modules$|wandb$)/.test(entry.name))
          continue;
        const file = path.join(directory, entry.name);
        if (entry.isDirectory()) await walk(file, depth - 1);
        else if (entry.isFile() && (entry.name === "output.json" || entry.name.endsWith(".parquet")))
          files.push(path.relative(this.root, file));
      }
    };
    for (const name of ["artifacts", "generated-data"]) await walk(path.join(this.root, name), 4);
    return { root: this.root, paths: files.sort() };
  }

  async open(requested: string, expected?: unknown, trusted = false) {
    let file = path.resolve(this.root, requested);
    if ((await fs.stat(file)).isDirectory()) {
      const nested = path.join(file, "dataset/output.json");
      file = await fs.access(nested).then(
        () => nested,
        () => path.join(file, "output.json"),
      );
    }
    if ((await fs.lstat(file)).isSymbolicLink())
      throw Error("Choose the actual dataset file rather than a symlink.");
    file = await fs.realpath(file);
    const relative = path.relative(await fs.realpath(this.root), file);
    if (
      !trusted &&
      ![...this.sources.values()].includes(file) &&
      (relative.startsWith(`..${path.sep}`) || relative === ".." || path.isAbsolute(relative))
    )
      throw Error("Choose an existing dataset inside this workspace.");
    const text = await fs.readFile(file, "utf8");
    const data = JSON.parse(text);
    decode(data);
    if (expected !== undefined && !isDeepStrictEqual(data, expected))
      throw new DatasetConflict(
        "This file does not match the dataset you opened, or it changed on disk. Choose the original file. Your edits are still in the viewer.",
      );
    let sourceId = [...this.sources].find(([, location]) => location === file)?.[0];
    if (!sourceId) {
      sourceId = randomUUID();
      this.sources.set(sourceId, file);
    }
    return {
      mounted: true as const,
      data,
      revision: hash(text),
      label: path.basename(file),
      path: file,
      sourceId,
      /** Saving rewrites formatting (indentation, escapes) though never values. */
      reformats: serialize(data) !== text,
    };
  }

  /** Rows on disk for a handle, used to scope validation to edited tasks; stale revisions conflict first. */
  async rows(sourceId: string, revision: string) {
    const file = this.sources.get(sourceId);
    if (!file)
      throw Error("Reconnect the existing dataset file before saving. Your edits are still in the viewer.");
    const text = await fs.readFile(file, "utf8");
    if (hash(text) !== revision) throw new DatasetConflict(CHANGED_ON_DISK);
    return decode(JSON.parse(text));
  }

  async save(sourceId: string, revision: string, data: unknown) {
    const file = this.sources.get(sourceId);
    if (!file)
      throw Error("Reconnect the existing dataset file before saving. Your edits are still in the viewer.");
    if (this.saving) throw Error("Another save is in progress.");
    this.saving = true;
    try {
      const stat = await fs.lstat(file);
      if (stat.isSymbolicLink()) throw Error("Choose the actual dataset file rather than a symlink.");
      if (hash(await fs.readFile(file, "utf8")) !== revision) throw new DatasetConflict(CHANGED_ON_DISK);
      const text = serialize(data);
      const temporary = `${file}.${randomUUID()}.tmp`;
      try {
        await fs.writeFile(temporary, text, { mode: stat.mode });
        await fs.rename(temporary, file);
        if (hash(await fs.readFile(file, "utf8")) !== hash(text))
          throw Error(
            "The saved file does not match the dataset that was written. Check it before reusing it.",
          );
      } finally {
        await fs.rm(temporary, { force: true });
      }
      return { revision: hash(text), path: file, sourceId };
    } finally {
      this.saving = false;
    }
  }
}
