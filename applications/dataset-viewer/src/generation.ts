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

export interface YieldRow {
  stage: string;
  input: unknown;
  forwarded: unknown;
  rejected: unknown;
  rate: unknown;
  duration: unknown;
  execution?: string;
}

export interface DurationSummary {
  active_sec: number;
  reused_sec: number;
  total_sec: number;
}

export interface QualityCriterionSummary {
  gate: string;
  criterion: string;
  passed_count: number;
  failed_count: number;
  invalid_count: number;
  evaluated_count: number;
  average_score: number | null;
  min_score?: number;
}

export interface QualityGateSummary {
  gate: string;
  accepted_count: number;
  rejected_count: number;
  evaluated_count: number;
  criteria: QualityCriterionSummary[];
}

export interface AttemptSummaryRow {
  column: string;
  stage?: string;
  row_count: number;
  recorded_count: number;
  total_attempts: number;
  average_attempts: number | null;
}

export interface QualificationSummary {
  status: string;
  score: number | null;
  reason: string | null;
  report: string | null;
}

export function yieldRows(metadata: Record<string, unknown>): YieldRow[] {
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
  return stages.map((s) => {
    const stageTiming = record(
      timing.find((t) => (record(t).stage ?? record(t).name) === (s.stage ?? s.name)),
    );
    return {
      stage: String(s.stage ?? s.name ?? "Unknown"),
      input: s.input_count ?? s.input,
      forwarded: s.forwarded_count ?? s.forwarded,
      rejected: s.rejected_count ?? s.rejected,
      rate: s.yield_rate,
      duration: stageTiming.duration_sec,
      execution: typeof stageTiming.execution === "string" ? stageTiming.execution : undefined,
    };
  });
}

export function durationSummary(metadata: Record<string, unknown>): DurationSummary | null {
  const overall = record(record(record(metadata["metrics.json"]).duration_metrics).overall);
  if (typeof overall.total_sec !== "number") return null;
  return {
    active_sec: typeof overall.active_sec === "number" ? overall.active_sec : 0,
    reused_sec: typeof overall.reused_sec === "number" ? overall.reused_sec : 0,
    total_sec: overall.total_sec,
  };
}

export function qualityGateMetrics(metadata: Record<string, unknown>): QualityGateSummary[] {
  const metrics = record(metadata["metrics.json"]);
  const gates = record(metrics.quality_metrics).gates;
  if (!Array.isArray(gates)) return [];
  return gates.map((rawGate) => {
    const gateObj = record(rawGate);
    const gateName = String(gateObj.gate ?? "Unknown gate");
    const accepted = Number(gateObj.accepted_count ?? 0);
    const rejected = Number(gateObj.rejected_count ?? 0);
    const evaluated = Number(gateObj.evaluated_count ?? accepted + rejected);
    const rawCriteria = Array.isArray(gateObj.criteria) ? gateObj.criteria.map(record) : [];
    const criteria: QualityCriterionSummary[] = rawCriteria.map((c) => {
      const passed = Number(c.passed_count ?? 0);
      const failed = Number(c.failed_count ?? 0);
      const invalid = Number(c.invalid_count ?? 0);
      return {
        gate: gateName,
        criterion: String(c.criterion ?? c.name ?? "criterion"),
        passed_count: passed,
        failed_count: failed,
        invalid_count: invalid,
        evaluated_count: Number(c.evaluated_count ?? passed + failed + invalid),
        average_score: typeof c.average_score === "number" ? c.average_score : null,
        min_score: typeof c.min_score === "number" ? c.min_score : undefined,
      };
    });
    return {
      gate: gateName,
      accepted_count: accepted,
      rejected_count: rejected,
      evaluated_count: evaluated,
      criteria,
    };
  });
}

/** Normalize run-level attempt metrics (handling ColumnAttemptMetric omitting recorded_count). */
export function attemptRows(
  metadata: Record<string, unknown>,
  fallback: AttemptSummaryRow[],
): { rows: AttemptSummaryRow[]; fromMetrics: boolean } {
  const stored = record(record(metadata["metrics.json"]).attempt_metrics).columns;
  if (!Array.isArray(stored)) return { rows: fallback, fromMetrics: false };
  return {
    fromMetrics: true,
    rows: stored.map((raw) => {
      const col = record(raw);
      const rowCount = Number(col.row_count ?? 0);
      const recordedCount =
        typeof col.recorded_count === "number" ? col.recorded_count : rowCount;
      const totalAttempts = Number(col.total_attempts ?? 0);
      return {
        column: String(col.column ?? ""),
        stage: typeof col.stage === "string" ? col.stage : undefined,
        row_count: rowCount,
        recorded_count: recordedCount,
        total_attempts: totalAttempts,
        average_attempts:
          typeof col.average_attempts === "number"
            ? col.average_attempts
            : recordedCount > 0
              ? totalAttempts / recordedCount
              : null,
      };
    }),
  };
}

export function rowTitle(row: RecordRow, index?: number): string {
  const title = record(row.dataset_task).title ?? record(row.blueprint).title;
  if (typeof title === "string" && title.trim()) return title.trim();
  if (typeof row.scenario_description === "string" && row.scenario_description.trim()) {
    const firstLine = row.scenario_description
      .trim()
      .split(/\r?\n/)[0]
      .replace(/^#+\s*/, "")
      .trim();
    if (firstLine) return firstLine.length > 84 ? `${firstLine.slice(0, 81)}…` : firstLine;
  }
  if (typeof row.input_id === "string" && row.input_id.trim()) return row.input_id.trim();
  return index !== undefined ? `Row ${index + 1}` : "Generation row";
}

export function rowIdentifier(row: RecordRow, index: number): string {
  if (typeof row.input_id === "string" && row.input_id.trim()) return row.input_id.trim();
  const taskId = record(row.dataset_task).task_id;
  if (typeof taskId === "string" && taskId.trim()) return taskId.trim();
  return `row-${index + 1}`;
}

export function qualificationSummary(row: RecordRow): QualificationSummary | null {
  if (row.qualification == null || typeof row.qualification !== "object" || Array.isArray(row.qualification))
    return null;
  const q = record(row.qualification);
  if (!q.status && q.score == null && !q.reason && !q.report) return null;
  return {
    status: String(q.status ?? "unknown"),
    score: typeof q.score === "number" ? q.score : null,
    reason: typeof q.reason === "string" ? q.reason : null,
    report: typeof q.report === "string" ? q.report : null,
  };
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

export interface PipelineStageMeta {
  key: string;
  short: string;
  label: string;
  attemptColumns: readonly string[];
  tab: "structure" | "state";
}

export const PIPELINE_STAGES: readonly PipelineStageMeta[] = [
  {
    key: "scenario_description",
    short: "S",
    label: "Scenario",
    attemptColumns: ["scenario_description"],
    tab: "structure",
  },
  {
    key: "blueprint",
    short: "B",
    label: "Blueprint",
    attemptColumns: ["blueprint"],
    tab: "structure",
  },
  {
    key: "dataset_task",
    short: "T",
    label: "Task",
    attemptColumns: ["dataset_task"],
    tab: "structure",
  },
  {
    key: "tool_state",
    short: "E",
    label: "Initial state",
    attemptColumns: ["tool_state"],
    tab: "state",
  },
  {
    key: "verifier",
    short: "V",
    label: "Verifier",
    attemptColumns: ["verifier", "verifier_checks", "verifier_oracles"],
    tab: "structure",
  },
];

const contentFields = PIPELINE_STAGES.map((stage) => stage.key);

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
