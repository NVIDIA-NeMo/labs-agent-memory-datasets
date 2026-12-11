/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { z } from "zod";

const strings = z.array(z.string());
export const checkSchema = z
  .object({ check_id: z.string().min(1), type: z.string(), description: z.string().min(1) })
  .passthrough();
export const completionCheckSchema = z.discriminatedUnion("type", [
  z
    .object({
      check_id: z.string().regex(/^[A-Za-z0-9_-]{1,64}$/),
      type: z.literal("agent_response_includes"),
      category: z.enum(["current_instructions", "memory_application"]),
      description: z.string().min(1),
      key_detail: z.string().min(1),
      weight: z.number().positive().optional(),
    })
    .strict(),
  z
    .object({
      check_id: z.string().regex(/^[A-Za-z0-9_-]{1,64}$/),
      type: z.literal("tool_state"),
      category: z.enum(["current_instructions", "memory_application"]),
      description: z.string().min(1),
      server: z.string().min(1),
      query: z.string().min(1),
      role: z.enum(["outcome", "invariant"]).optional(),
      weight: z.number().positive().optional(),
    })
    .strict(),
]);
const probeSchema = z
  .object({ probe_id: z.string(), expected_in: z.enum(["write", "read"]), description: z.string().nullish() })
  .passthrough();
const stepSchema = z
  .object({
    step_id: z.string().min(1),
    name: z.string().min(1),
    workload: z
      .object({
        workload_id: z.string(),
        user_turns: strings.min(1).max(1),
        checks: z.array(checkSchema).optional(),
        memory_probes: z.array(probeSchema).optional(),
      })
      .passthrough(),
  })
  .passthrough();
const briefSchema = z
  .object({
    summary: z.string(),
    key_details: strings,
    write_dependency_ids: strings,
    read_dependency_ids: strings,
  })
  .passthrough();
const factSchema = z
  .object({
    dependency_id: z.string(),
    fact: z.string(),
    written_in_step_index: z.number().int(),
    read_in_step_indices: z.array(z.number().int()),
  })
  .passthrough();
// Passthrough and no defaults: decode() must be lossless so saves never drop or add keys.
export const environmentSchema = z
  .object({
    mcp_servers: z.array(
      z.object({ name: z.string().min(1), tools: strings.nullable().optional() }).passthrough(),
    ),
  })
  .passthrough();
export const rowSchema = z
  .object({
    dataset_task: z
      .object({
        task_id: z.string(),
        title: z.string(),
        description: z.string(),
        stressors: strings,
        steps: z.array(stepSchema).min(1),
        environment: environmentSchema.nullish(),
      })
      .passthrough(),
    blueprint: z
      .object({
        title: z.string(),
        description: z.string(),
        stressors: strings,
        dependencies: z.array(factSchema),
        step_briefs: z.array(briefSchema),
      })
      .passthrough(),
    tool_state: z.record(z.string(), z.unknown()).optional(),
    verifier: z
      .object({
        steps: z.array(
          z
            .object({
              step_id: z.string(),
              memory_probes: z.array(probeSchema),
              checks: z.array(checkSchema),
              oracle: z
                .object({ calls: z.array(z.object({ server: z.string(), tool: z.string() }).passthrough()) })
                .passthrough()
                .nullish(),
            })
            .passthrough(),
        ),
      })
      .passthrough()
      .optional(),
  })
  .passthrough()
  .superRefine((row, ctx) => {
    const count = row.dataset_task.steps.length;
    if (row.blueprint.step_briefs.length !== count)
      ctx.addIssue({ code: "custom", message: "Task steps and blueprint briefs must have the same length." });
    if (
      row.blueprint.dependencies.some(
        (d) =>
          d.written_in_step_index < 1 ||
          d.written_in_step_index > count ||
          d.read_in_step_indices.some((i) => i < 1 || i > count),
      )
    )
      ctx.addIssue({ code: "custom", message: "Fact indices must point to existing steps." });
  });
export type Row = z.infer<typeof rowSchema>;
export type Fact = z.infer<typeof factSchema>;
export const draftSchema = z.object({
  name: z.string().min(1),
  instruction: z.string().min(1),
  summary: z.string().min(1),
  key_details: strings,
  checks: z
    .array(completionCheckSchema)
    .min(2)
    .refine(
      (checks) => new Set(checks.map((c) => c.check_id)).size === checks.length,
      "Completion check IDs must be unique.",
    ),
});
export type Draft = z.infer<typeof draftSchema>;
export interface CatalogServer {
  name: string;
  tools: { name: string; description?: string }[];
  seed_schema: unknown;
}

export function decode(data: unknown): Row[] {
  const value = data as { rows?: unknown };
  return z
    .array(rowSchema)
    .min(1)
    .parse(Array.isArray(data) ? data : (value?.rows ?? [data]));
}

/** Indices of tasks that differ from the opened dataset; unchanged tasks are never re-validated. */
export function changedRows(rows: Row[], original: Row[]): number[] {
  return rows.flatMap((row, i) => (JSON.stringify(row) === JSON.stringify(original[i]) ? [] : [i]));
}

/** Keep every redundant graph representation aligned, retaining custom probes. */
export function synchronize(
  row: Row,
  oldFacts = new Map(row.blueprint.dependencies.map((d) => [d.dependency_id, d.fact])),
): void {
  const facts = row.blueprint.dependencies;
  row.blueprint.step_briefs.forEach((brief, i) => {
    brief.write_dependency_ids = facts
      .filter((d) => d.written_in_step_index === i + 1)
      .map((d) => d.dependency_id);
    brief.read_dependency_ids = facts
      .filter((d) => d.read_in_step_indices.includes(i + 1))
      .map((d) => d.dependency_id);
    const step = row.dataset_task.steps[i];
    if (!step) return;
    const verifier = row.verifier?.steps.find((v) => v.step_id === step.step_id);
    const holder = verifier ?? step.workload;
    holder.memory_probes = [
      ...(holder.memory_probes ?? []).filter((p) => !oldFacts.has(p.probe_id)),
      ...(["write", "read"] as const).flatMap((expected_in) =>
        brief[`${expected_in}_dependency_ids`].map((probe_id) => {
          const existing = (holder.memory_probes ?? []).find(
            (p) => p.probe_id === probe_id && p.expected_in === expected_in,
          );
          const fact = facts.find((d) => d.dependency_id === probe_id)!.fact;
          return {
            ...existing,
            probe_id,
            expected_in,
            description: existing && oldFacts.get(probe_id) === fact ? existing.description : fact,
          };
        }),
      ),
    ];
  });
}

export function change(row: Row, edit: (copy: Row) => void): Row {
  const copy = structuredClone(row);
  const facts = new Map(copy.blueprint.dependencies.map((d) => [d.dependency_id, d.fact]));
  edit(copy);
  synchronize(copy, facts);
  return copy;
}

export function setEnvironmentServers(row: Row, servers: Record<string, string[] | null>): Row {
  return change(row, (copy) => {
    const environment = copy.dataset_task.environment;
    copy.dataset_task.environment = {
      ...environment,
      mcp_servers: Object.entries(servers).map(([name, tools]) => ({
        ...environment?.mcp_servers.find((server) => server.name === name),
        name,
        tools,
      })),
    };
  });
}

export function connect(row: Row, source: number, target: number, id: string | null, text: string): Row {
  if (source >= target || source < 1 || target > row.dataset_task.steps.length)
    throw Error("Facts must flow from an earlier step to a later step.");
  return change(row, (copy) => {
    const fact = copy.blueprint.dependencies.find((d) => d.dependency_id === id);
    if (fact) {
      if (fact.written_in_step_index !== source) throw Error("Choose a fact established by the source step.");
      fact.read_in_step_indices = [...new Set([...fact.read_in_step_indices, target])].sort((a, b) => a - b);
    } else {
      if (!text.trim()) throw Error("Describe the exact reusable fact.");
      copy.blueprint.dependencies.push({
        dependency_id: `dep-${crypto.randomUUID()}`,
        fact: text.trim(),
        written_in_step_index: source,
        read_in_step_indices: [target],
      });
    }
  });
}

export function reorder(row: Row, ids: string[]): Row {
  const steps = row.dataset_task.steps;
  if (
    ids.length !== steps.length ||
    new Set(ids).size !== steps.length ||
    ids.some((id) => !steps.some((s) => s.step_id === id))
  )
    throw Error("Invalid step order.");
  return change(row, (copy) => {
    const index = (old: number) => ids.indexOf(steps[old - 1].step_id) + 1;
    copy.blueprint.dependencies.forEach((d) => {
      d.written_in_step_index = index(d.written_in_step_index);
      d.read_in_step_indices = d.read_in_step_indices.map(index).sort((a, b) => a - b);
      if (d.read_in_step_indices.some((i) => i <= d.written_in_step_index))
        throw Error(
          `Move blocked: “${d.fact}” would be read before it is established. Edit its dependencies first.`,
        );
    });
    copy.dataset_task.steps = ids.map((id) => copy.dataset_task.steps.find((s) => s.step_id === id)!);
    copy.blueprint.step_briefs = ids.map(
      (id) => copy.blueprint.step_briefs[steps.findIndex((s) => s.step_id === id)],
    );
    if (copy.verifier) copy.verifier.steps.sort((a, b) => ids.indexOf(a.step_id) - ids.indexOf(b.step_id));
  });
}

export function removeStep(row: Row, id: string): Row {
  return change(row, (copy) => {
    const n = copy.dataset_task.steps.findIndex((s) => s.step_id === id) + 1;
    if (!n) throw Error("Step no longer exists.");
    if (copy.dataset_task.steps.length <= 2) throw Error("A task needs at least two steps.");
    copy.dataset_task.steps.splice(n - 1, 1);
    copy.blueprint.step_briefs.splice(n - 1, 1);
    if (copy.verifier) copy.verifier.steps = copy.verifier.steps.filter((s) => s.step_id !== id);
    copy.blueprint.dependencies = copy.blueprint.dependencies
      .filter((d) => d.written_in_step_index !== n)
      .map((d) => ({
        ...d,
        written_in_step_index:
          d.written_in_step_index > n ? d.written_in_step_index - 1 : d.written_in_step_index,
        read_in_step_indices: d.read_in_step_indices.filter((i) => i !== n).map((i) => (i > n ? i - 1 : i)),
      }))
      .filter((d) => d.read_in_step_indices.length);
    copy.n_task_steps = copy.dataset_task.steps.length;
  });
}

export function addStep(row: Row, after: number, draft: Draft, reads: string[]): Row {
  draftSchema.parse(draft);
  if (after < 1 || after > row.dataset_task.steps.length) throw Error("Choose an insertion position.");
  if (
    !reads.length ||
    reads.some(
      (id) =>
        !row.blueprint.dependencies.some((d) => d.dependency_id === id && d.written_in_step_index <= after),
    )
  )
    throw Error("Select at least one fact established before the new step.");
  return change(row, (copy) => {
    const step_id = crypto.randomUUID();
    copy.dataset_task.steps.splice(after, 0, {
      step_id,
      name: draft.name,
      workload: {
        workload_id: crypto.randomUUID(),
        user_turns: [draft.instruction],
        ...(!copy.verifier ? { checks: draft.checks } : {}),
      },
    });
    copy.blueprint.step_briefs.splice(after, 0, {
      summary: draft.summary,
      key_details: draft.key_details,
      read_dependency_ids: [],
      write_dependency_ids: [],
    });
    copy.blueprint.dependencies.forEach((d) => {
      if (d.written_in_step_index > after) d.written_in_step_index++;
      d.read_in_step_indices = d.read_in_step_indices.map((i) => (i > after ? i + 1 : i));
      if (reads.includes(d.dependency_id)) d.read_in_step_indices.push(after + 1);
    });
    copy.verifier?.steps.splice(after, 0, { step_id, memory_probes: [], checks: draft.checks, oracle: null });
    copy.n_task_steps = copy.dataset_task.steps.length;
  });
}

export function problems(row: Row): string[] {
  const errors: string[] = [];
  const { steps, environment } = row.dataset_task;
  const servers = environment
    ? Object.fromEntries(environment.mcp_servers.map((s) => [s.name, s.tools ?? null]))
    : null;
  if (steps.length < 2) errors.push("A task needs at least two steps.");
  if (steps.length !== row.blueprint.step_briefs.length) errors.push("Step and blueprint counts differ.");
  if (new Set(steps.map((s) => s.step_id)).size !== steps.length) errors.push("Step IDs must be unique.");
  if (
    new Set(row.blueprint.dependencies.map((d) => d.dependency_id)).size !== row.blueprint.dependencies.length
  )
    errors.push("Fact IDs must be unique.");
  row.blueprint.dependencies.forEach((d) => {
    if (
      !d.fact.trim() ||
      !d.read_in_step_indices.length ||
      d.written_in_step_index < 1 ||
      d.written_in_step_index > steps.length ||
      d.read_in_step_indices.some((i) => i <= d.written_in_step_index || i > steps.length)
    )
      errors.push(`Invalid fact: ${d.dependency_id}.`);
  });
  steps.forEach((step, i) => {
    if (!step.name.trim() || !step.workload.user_turns[0]?.trim())
      errors.push(`Step ${i + 1}: name and instruction are required.`);
    const writes = row.blueprint.dependencies
      .filter((d) => d.written_in_step_index === i + 1)
      .map((d) => d.dependency_id)
      .sort();
    const reads = row.blueprint.dependencies
      .filter((d) => d.read_in_step_indices.includes(i + 1))
      .map((d) => d.dependency_id)
      .sort();
    const brief = row.blueprint.step_briefs[i];
    if (
      !brief ||
      JSON.stringify([...brief.write_dependency_ids].sort()) !== JSON.stringify(writes) ||
      JSON.stringify([...brief.read_dependency_ids].sort()) !== JSON.stringify(reads)
    )
      errors.push(`Step ${i + 1}: blueprint references differ from facts.`);
    const v = row.verifier?.steps.find((s) => s.step_id === step.step_id);
    if (row.verifier && !v) errors.push(`Step ${i + 1}: verifier is missing.`);
    const checks = v?.checks ?? step.workload.checks ?? [];
    const probes = v?.memory_probes ?? step.workload.memory_probes;
    if (probes)
      for (const [expected_in, ids] of [
        ["write", writes],
        ["read", reads],
      ] as const) {
        for (const id of ids)
          if (!probes.some((p) => p.probe_id === id && p.expected_in === expected_in))
            errors.push(`Step ${i + 1}: ${expected_in} memory probe for ${id} is missing.`);
      }
    if (checks.length < 2) errors.push(`Step ${i + 1}: at least two completion checks are required.`);
    for (const check of checks)
      if (servers && typeof check.server === "string" && !(check.server in servers))
        errors.push(`Step ${i + 1}: check uses disabled server ${check.server}.`);
    for (const call of v?.oracle?.calls ?? []) {
      if (
        servers &&
        (!(call.server in servers) ||
          (servers[call.server] !== null && !servers[call.server]?.includes(call.tool)))
      )
        errors.push(`Step ${i + 1}: oracle uses disabled tool ${call.server}.${call.tool}.`);
    }
  });
  return errors;
}
