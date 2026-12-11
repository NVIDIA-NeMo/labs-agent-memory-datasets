/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { parquetMetadata, parquetReadObjects, parquetSchema, type SchemaTree } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import { isInteger, parse as parseLosslessJson } from "lossless-json";
import { z } from "zod";
import { decode } from "./model";

export type RecordRow = Record<string, unknown>;
export interface Generation {
  id?: string;
  label: string;
  artifacts: { path: string; kind: "rows" | "metadata" }[];
  metadata: Record<string, unknown>;
  warnings: string[];
}
export interface Inspection {
  generation: Generation;
  data: unknown;
  artifact?: (path: string) => Promise<{ data: unknown; kind: string }>;
}

export function record(value: unknown): RecordRow {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as RecordRow) : {};
}
export function records(data: unknown): RecordRow[] {
  const values = Array.isArray(data)
    ? data
    : Array.isArray(record(data).rows)
      ? (record(data).rows as unknown[])
      : [data];
  if (!values.every((v) => v && typeof v === "object" && !Array.isArray(v)))
    throw Error("Expected a dataset object, an array of rows, or a rows envelope.");
  return values as RecordRow[];
}
export function finalDataset(data: unknown): boolean {
  try {
    if (records(data).some((r) => r.candidate_rejection_reason || r.candidate_rejection_stage)) return false;
    decode(data);
    return true;
  } catch {
    return false;
  }
}

/** Keep large Parquet integers exact in JSON exports instead of rounding them. */
export function jsonValues(data: unknown): unknown {
  return JSON.parse(
    JSON.stringify(data, (_key, value) =>
      typeof value === "bigint"
        ? Number.isSafeInteger(Number(value))
          ? Number(value)
          : value.toString()
        : value,
    ),
  );
}
export async function readParquet(file: ArrayBuffer): Promise<RecordRow[]> {
  const metadata = parquetMetadata(file);
  const rows = jsonValues(await parquetReadObjects({ file, metadata, compressors })) as RecordRow[];
  const encoded = metadata.key_value_metadata?.filter((item) => item.key === "data_designer.json_storage");
  if (!encoded?.length) return rows;
  if (encoded.length !== 1 || typeof encoded[0].value !== "string")
    throw Error("Invalid DD JSON storage metadata.");
  const plan = z.object({
    version: z.literal(1),
    columns: z.record(z.string(), z.array(z.array(z.string().nullable())).min(1)),
  }).strict().parse(JSON.parse(encoded[0].value));
  const schema = parquetSchema(metadata);
  for (const [name, paths] of Object.entries(plan.columns)) {
    const columns = schema.children.filter((column) => column.element.name === name);
    if (columns.length !== 1) throw Error(`Missing or duplicate DD JSON storage column '${name}'.`);
    for (const path of paths) validateStoragePath(columns[0], path, name);
    for (let i = 0; i < paths.length; i++)
      for (const other of paths.slice(i + 1)) {
        const prefix = paths[i].slice(0, Math.min(paths[i].length, other.length));
        if (prefix.every((step, depth) => step === other[depth]))
          throw Error("Overlapping DD JSON storage paths.");
      }
    for (const [index, row] of rows.entries()) {
      if (!Object.hasOwn(row, name)) throw Error(`Missing DD JSON storage column: ${name}`);
      try {
        for (const path of paths) row[name] = decodeStoredValue(row[name], path);
      } catch (error) {
        throw Error(`Cannot decode DD JSON storage column '${name}', row ${index}: ${String(error)}`);
      }
    }
  }
  return rows;
}

/** Validate the physical contract even for empty batches and null-valued rows. */
function validateStoragePath(node: SchemaTree, path: (string | null)[], column: string): void {
  const invalid = () => Error(`Invalid DD JSON storage path in column '${column}'.`);
  if (!path.length) {
    if (node.element.converted_type !== "UTF8" && node.element.logical_type?.type !== "STRING")
      throw invalid();
    return;
  }
  const [head, ...tail] = path;
  const list = node.element.converted_type === "LIST" || node.element.logical_type?.type === "LIST";
  if (head === null) {
    // DD/PyArrow writes the standard LIST -> repeated list -> element layout.
    const repeated = node.children[0];
    if (!list || node.children.length !== 1 || repeated.children.length !== 1) throw invalid();
    validateStoragePath(repeated.children[0], tail, column);
  } else {
    if (node.element.type || list || node.element.converted_type === "MAP") throw invalid();
    const children = node.children.filter((child) => child.element.name === head);
    if (children.length !== 1) throw invalid();
    validateStoragePath(children[0], tail, column);
  }
}

/** Decode only metadata-declared leaves; JSON-looking strings inside them remain text. */
function decodeStoredValue(value: unknown, path: (string | null)[]): unknown {
  if (value === null) return null;
  if (!path.length) {
    if (typeof value !== "string") throw Error("Expected text at a DD JSON storage leaf.");
    return parseLosslessJson(value, null, {
      parseNumber(token) {
        const number = Number(token);
        // Keep the source digits for unsafe integers, just as for native Parquet bigint values.
        return isInteger(token) && !Number.isSafeInteger(number) ? token : number;
      },
      onDuplicateKey: ({ newValue }) => newValue, // Match JSON.parse's last-key-wins behavior.
    });
  }
  const [head, ...tail] = path;
  if (head === null) {
    if (!Array.isArray(value)) throw Error("Expected an array on a DD JSON storage path.");
    return value.map((item) => decodeStoredValue(item, tail));
  }
  if (!value || typeof value !== "object" || Array.isArray(value))
    throw Error("Expected an object on a DD JSON storage path.");
  const object = value as RecordRow;
  if (Object.hasOwn(object, head)) object[head] = decodeStoredValue(object[head], tail);
  return object;
}
export async function importDataset(file: File): Promise<unknown> {
  const data = file.name.toLowerCase().endsWith(".parquet")
    ? await readParquet(await file.arrayBuffer())
    : JSON.parse(await file.text());
  records(data);
  return data;
}

export function yieldRows(metadata: Record<string, unknown>) {
  const metrics = record(metadata["metrics.json"]);
  const current = record(metrics.yield_metrics);
  const legacy = record(metadata["yield-summary.json"]);
  const source = Array.isArray(current.stages) ? current : legacy;
  const stages = Array.isArray(source.stages) ? source.stages.map(record) : [];
  const durations = record(metrics.duration_metrics);
  const workflow = record(metadata["workflow-metadata.json"]);
  const timing = Array.isArray(durations.stages)
    ? durations.stages
    : Array.isArray(workflow.stages)
      ? workflow.stages
      : [];
  return stages.map((s) => ({
    stage: String(s.stage ?? s.name ?? "Unknown"),
    input: s.input_count ?? s.input,
    forwarded: s.forwarded_count ?? s.forwarded,
    rejected: s.rejected_count ?? s.rejected,
    rate: s.yield_rate,
    duration: record(timing.find((t) => (record(t).stage ?? record(t).name) === (s.stage ?? s.name)))
      .duration_sec,
  }));
}
export function percent(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
}

export type RowOutcome = "successful" | "rejected" | "pending";
export interface InspectedRow {
  row: RecordRow;
  source: string;
  outcome: RowOutcome;
  stage: string;
}

export function inspectRows(data: unknown, source = ""): InspectedRow[] {
  const stage = source.match(/(?:^|[/\\])stage-\d+-([^/\\]+)/)?.[1] ?? "";
  return records(data).map((row) => {
    const rejected =
      Boolean(row.candidate_rejection_stage || row.candidate_rejection_reason) ||
      /(?:^|\/)rejected\.parquet$/.test(source);
    const successful =
      /(?:^|\/)accepted\.parquet$/.test(source) ||
      /(?:^|\/)dataset\//.test(source) ||
      (!source && finalDataset([row]));
    return {
      row,
      source,
      stage: String(row.candidate_rejection_stage || stage),
      outcome: rejected ? "rejected" : successful ? "successful" : "pending",
    };
  });
}

/** Show each terminal outcome once, rather than repeating rows from every stage snapshot. */
export function outcomeSources(generation: Generation, hasPublishedRows: boolean): string[] {
  const paths = generation.artifacts.filter((a) => a.kind === "rows").map((a) => a.path);
  const rejected = paths.filter((p) => /\/filter\/rejected\.parquet$/.test(p));
  if (hasPublishedRows) return rejected;
  const batches = paths.filter((p) => /stage-.*\/parquet-files\//.test(p));
  const lastStage = batches
    .map((p) => p.slice(0, p.indexOf("/parquet-files/")))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
    .at(-1);
  // Accepted rows exclude rejected candidates from the same stage snapshot.
  const accepted = paths.filter((p) => p.startsWith(`${lastStage}/filter/accepted.`));
  return [
    ...(accepted.length ? accepted : batches.filter((p) => p.startsWith(`${lastStage}/`))),
    ...rejected,
  ];
}

export function rejectionCriteria(row: RecordRow): RecordRow[] {
  let value = row.candidate_rejection_criteria;
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      return [];
    }
  }
  return Array.isArray(value) ? value.map(record) : [];
}

const contentFields = ["scenario_description", "blueprint", "dataset_task", "tool_state", "verifier"];

function contentField(stage: string): string | undefined {
  if (/scenario/.test(stage)) return "scenario_description";
  if (/blueprint/.test(stage)) return "blueprint";
  if (/environment|tool_state/.test(stage)) return "tool_state";
  if (/verifier/.test(stage)) return "verifier";
  if (/task/.test(stage)) return "dataset_task";
  return undefined;
}

export function contentStatus(entry: InspectedRow, field: string): "Accepted" | "Rejected" | "Not assessed" {
  const { row, stage, outcome } = entry;
  const failedFields = rejectionCriteria(row).map((criterion) =>
    contentField(String(criterion.column ?? "")),
  );
  if (outcome === "rejected" && (contentField(stage) === field || failedFields.includes(field)))
    return "Rejected";
  if (field === "blueprint" && record(row.task_blueprint_validation).is_valid === false) return "Rejected";
  // Later pipeline output proves that earlier content advanced past its gate.
  const position = contentFields.indexOf(field);
  const stagePosition = contentFields.indexOf(contentField(stage) ?? "");
  if (stagePosition > position || contentFields.slice(position + 1).some((next) => row[next] != null))
    return "Accepted";
  if (outcome === "successful" && (!stage || contentField(stage) === field)) return "Accepted";
  return "Not assessed";
}
