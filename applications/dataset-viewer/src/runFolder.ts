/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { importDataset, records, type Inspection } from "./generation";

const metadataNames = new Set([
  "metrics.json",
  "yield-summary.json",
  "workflow-metadata.json",
  "metadata.json",
  "summary.json",
  "qualification-run.json",
]);
const isCandidateReport = (relPath: string) => /^evidence\/candidate-[^/]+\/report\.json$/i.test(relPath);
const isMetadataPath = (relPath: string) =>
  metadataNames.has(relPath.split("/").at(-1)!) || isCandidateReport(relPath);

/** Native folder selection supplies relative paths and Files, never server filesystem paths. */
export async function importRunFolder(files: File[]): Promise<Inspection & { parquet: boolean }> {
  const label = files[0]?.webkitRelativePath.split("/")[0];
  if (!label) throw Error("Choose a generation run folder.");
  const selected = new Map<string, File>();
  for (const file of files) {
    const parts = file.webkitRelativePath.split("/");
    if (parts.shift() !== label || parts.some((part) => part.startsWith("."))) continue;
    const name = parts.at(-1)!;
    if (
      parts
        .slice(0, -1)
        .some((part) => !/^(dataset|stage-.*|snapshots|parquet-files|filter|evidence|candidate-.*)$/.test(part))
    )
      continue;
    const rel = parts.join("/");
    if (name === "output.json" || /\.parquet$/i.test(name) || isMetadataPath(rel))
      selected.set(rel, file);
  }
  if (!selected.size)
    throw Error("Choose a run folder containing dataset files, stage folders, or generation metrics.");
  const generation: Inspection["generation"] = {
    id: crypto.randomUUID(),
    label,
    artifacts: [...selected.keys()]
      .sort()
      .map((path) => ({ path, kind: isMetadataPath(path) ? "metadata" : "rows" })),
    metadata: {},
    warnings: [],
  };
  const read = async (path: string): Promise<unknown> => {
    const file = selected.get(path);
    if (!file) throw Error("This artifact is not in the selected folder. Open the run folder again.");
    return /\.parquet$/i.test(path) ? importDataset(file) : JSON.parse(await file.text());
  };
  for (const name of ["metrics.json", "yield-summary.json", "workflow-metadata.json"]) {
    if (!selected.has(name)) continue;
    try {
      generation.metadata[name] = await read(name);
    } catch (error) {
      generation.warnings.push(`Cannot read ${name}: ${String(error)}`);
    }
  }
  const published = generation.artifacts.filter(
    (artifact) => artifact.kind === "rows" && /^(dataset\/)?[^/]+$/.test(artifact.path),
  );
  const json = published.find((artifact) => artifact.path.endsWith("output.json"));
  const parquet = published.filter((artifact) => /\.parquet$/i.test(artifact.path));
  if (json && parquet.length)
    throw Error("This run contains both JSON and Parquet datasets. Use Open file to choose one explicitly.");
  const data = json
    ? await read(json.path)
    : (await Promise.all(parquet.map(async (artifact) => records(await read(artifact.path))))).flat();
  records(data);
  return {
    generation,
    data,
    parquet: parquet.length > 0,
    artifact: async (path) => {
      const item = generation.artifacts.find((artifact) => artifact.path === path);
      if (!item) throw Error("Artifact is not in the selected folder.");
      return { data: await read(path), kind: item.kind };
    },
  };
}
