/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import fs from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { readParquet, records, type Generation } from "./src/generation";

const metadataNames = new Set([
  "metrics.json",
  "yield-summary.json",
  "workflow-metadata.json",
  "metadata.json",
  "summary.json",
  "qualification-run.json",
]);
const isCandidateReport = (relPath: string) =>
  /^evidence\/candidate-[^/]+\/report\.json$/i.test(relPath.replaceAll(path.sep, "/"));
const rowFile = (name: string) => /\.parquet$/i.test(name) || name === "output.json";
const inside = (root: string, file: string) => {
  const rel = path.relative(root, file);
  return rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel);
};

/** Read-only artifact handles never grant permission to overwrite a stage or Parquet file. */
export class GenerationFiles {
  private runs = new Map<string, { root: string; artifacts: Generation["artifacts"] }>();
  private mounts = new Map<string, boolean>();
  constructor(private workspace: string) {}

  private async authorize(requested: string, trusted = false) {
    const file = path.resolve(this.workspace, requested);
    if ((await fs.lstat(file)).isSymbolicLink())
      throw Error("Choose the actual dataset rather than a symlink.");
    const resolved = await fs.realpath(file);
    if (
      !trusted &&
      !Array.from(this.mounts).some(([mounted, directory]) =>
        directory ? inside(mounted, resolved) : mounted === resolved,
      ) &&
      !inside(await fs.realpath(this.workspace), resolved)
    )
      throw Error("Choose an existing dataset inside this workspace.");
    if (trusted) this.mounts.set(resolved, (await fs.stat(resolved)).isDirectory());
    return resolved;
  }
  private async read(file: string): Promise<unknown> {
    if (file.toLowerCase().endsWith(".parquet")) {
      const bytes = await fs.readFile(file);
      return readParquet(
        bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer,
      );
    }
    return JSON.parse(await fs.readFile(file, "utf8"));
  }
  async open(requested: string, trusted = false) {
    const location = await this.authorize(requested, trusted);
    const directory = (await fs.stat(location)).isDirectory();
    const root = directory ? location : path.dirname(location);
    const generation: Generation = {
      id: randomUUID(),
      label: path.basename(location),
      artifacts: [],
      metadata: {},
      warnings: [],
    };
    if (directory) {
      const walk = async (dir: string, depth: number): Promise<void> => {
        if (!depth) return;
        for (const entry of (await fs.readdir(dir, { withFileTypes: true })).sort((a, b) =>
          a.name.localeCompare(b.name),
        )) {
          const file = path.join(dir, entry.name);
          if (
            entry.isDirectory() &&
            /^(dataset|stage-.*|parquet-files|filter|snapshots|evidence|candidate-.*)$/.test(entry.name)
          )
            await walk(file, depth - 1);
          else if (entry.isFile()) {
            const rel = path.relative(root, file);
            const isMeta = metadataNames.has(entry.name) || isCandidateReport(rel);
            if (isMeta || rowFile(entry.name)) {
              generation.artifacts.push({
                path: rel,
                kind: isMeta ? "metadata" : "rows",
              });
            }
          }
        }
      };
      await walk(root, 5);
      // Only root summaries are eager; stage rows and details are read on demand.
      for (const name of ["metrics.json", "yield-summary.json", "workflow-metadata.json"]) {
        if (generation.artifacts.some((a) => a.path === name)) {
          try {
            generation.metadata[name] = await this.read(path.join(root, name));
          } catch (e) {
            generation.warnings.push(`Cannot read ${name}: ${String(e)}`);
          }
        }
      }
    } else
      generation.artifacts.push({
        path: path.basename(location),
        kind: metadataNames.has(path.basename(location)) ? "metadata" : "rows",
      });
    this.runs.set(generation.id!, { root, artifacts: generation.artifacts });
    // A run's published dataset is distinct from its intermediate/rejected artifacts.
    const published = generation.artifacts.filter(
      (a) =>
        a.kind === "rows" &&
        (directory ? a.path.startsWith(`dataset${path.sep}`) || !a.path.includes(path.sep) : true),
    );
    const json = published.find((a) => a.path.endsWith("output.json"));
    const parquet = published.filter((a) => a.path.endsWith(".parquet"));
    if (json && parquet.length)
      throw Error("Dataset contains both JSON and Parquet; choose a file explicitly.");
    let data: unknown = [];
    let sourcePath = "";
    if (!directory) {
      data = await this.read(location);
      if (generation.artifacts[0].kind === "metadata") {
        generation.metadata[path.basename(location)] = data;
        data = [];
      } else records(data);
      sourcePath = location;
    } else if (json) {
      sourcePath = path.join(root, json.path);
      data = await this.read(sourcePath);
      records(data);
    } else if (parquet.length) {
      const rows = [];
      for (const item of parquet) rows.push(...records(await this.read(path.join(root, item.path))));
      data = rows;
    }
    return {
      generation,
      data,
      sourcePath,
      generationOnly: /(?:^|[/\\])stage-[^/\\]+(?:[/\\]|$)/.test(location),
      label: path.basename(location),
      path: location,
    };
  }
  async artifact(id: string, relative: string) {
    const run = this.runs.get(id);
    const artifact = run?.artifacts.find((a) => a.path === relative);
    if (!run || !artifact) throw Error("Reopen the run before selecting an artifact.");
    const file = await fs.realpath(path.join(run.root, relative));
    if (!inside(run.root, file)) throw Error("Artifact is outside the opened run.");
    return { data: await this.read(file), kind: artifact.kind };
  }
}
