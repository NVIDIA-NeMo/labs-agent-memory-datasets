/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from "react";
import {
  Alert,
  Anchor,
  Badge,
  Button,
  Checkbox,
  Code,
  Divider,
  Group,
  JsonInput,
  MultiSelect,
  Select,
  Stack,
  Text,
  Textarea,
  TextInput,
} from "@mantine/core";
import Markdown from "react-markdown";
import { StepDetails } from "./StepDetails";
import { change, checkSchema, setEnvironmentServers, type CatalogServer, type Row } from "./model";

export function StepInspector({
  row,
  id,
  update,
  editing = false,
  onPendingChange,
}: {
  row: Row;
  id: string;
  update: (r: Row, group?: string) => void;
  editing?: boolean;
  onPendingChange: (pending: boolean) => void;
}) {
  const i = row.dataset_task.steps.findIndex((s) => s.step_id === id);
  const step = row.dataset_task.steps[i];
  const holder = row.verifier?.steps.find((s) => s.step_id === id) ?? step.workload;
  const currentChecks = JSON.stringify(holder.checks ?? [], null, 2);
  const [checks, setChecks] = useState(currentChecks);
  useEffect(() => setChecks(currentChecks), [currentChecks]);
  useEffect(() => {
    onPendingChange(checks !== currentChecks);
    return () => onPendingChange(false);
  }, [checks, currentChecks, onPendingChange]);
  const [error, setError] = useState("");
  const edit = (fn: (r: Row) => void, field: string) => update(change(row, fn), `${id}:${field}`);
  if (!editing) return (
    <Stack>
      {checks !== currentChecks && (
        <Text size="xs" c="orange" role="status">Checks have unapplied edits. Switch to Edit and apply them to include them in the dataset.</Text>
      )}
      <StepDetails row={row} id={id} />
    </Stack>
  );
  return (
    <Stack gap="md">
      <Group>
        <Badge>Step {i + 1}</Badge>
        <Text size="xs" c="dimmed">
          Instruction & metadata
        </Text>
      </Group>
      <TextInput
        label="Step name"
        value={step.name}
        onChange={(e) =>
          edit((r) => {
            r.dataset_task.steps[i].name = e.target.value;
          }, "name")
        }
      />
      <Textarea
        label="Instruction"
        description="The user request the agent receives in this step."
        minRows={6}
        autosize
        maxRows={14}
        value={step.workload.user_turns[0]}
        onChange={(e) =>
          edit((r) => {
            r.dataset_task.steps[i].workload.user_turns = [e.target.value];
          }, "instruction")
        }
      />
      <Divider label="Completion checks" />
      <JsonInput
        label="Checks JSON"
        description="Apply this field separately. At least two checks are required."
        value={checks}
        onChange={setChecks}
        minRows={6}
        maxRows={18}
        autosize
        formatOnBlur
      />
      {error && <Alert color="red">{error}</Alert>}
      <Button
        variant="light"
        onClick={() => {
          try {
            const parsed = checkSchema.array().min(2).parse(JSON.parse(checks));
            update(
              change(row, (r) => {
                const h = r.verifier?.steps.find((s) => s.step_id === id) ?? r.dataset_task.steps[i].workload;
                h.checks = parsed;
              }),
            );
            setError("");
          } catch (e) {
            setError(String(e));
          }
        }}
      >
        Apply checks JSON
      </Button>
      {Boolean(holder.oracle) && (
        <Alert color="yellow" title="Oracle review">
          Instruction or tool changes may require regenerating the existing oracle. Saving validates
          structure; it does not replay tool calls.
          <Button
            size="xs"
            variant="light"
            color="orange"
            mt="sm"
            onClick={() =>
              update(
                change(row, (r) => {
                  const v = r.verifier?.steps.find((s) => s.step_id === id);
                  if (v) v.oracle = null;
                }),
              )
            }
          >
            Clear this step’s oracle
          </Button>
        </Alert>
      )}
      <Text size="xs" c="dimmed">
        Step ID <Code>{id}</Code>
      </Text>
    </Stack>
  );
}

export function FactInspector({
  row,
  id,
  update,
  editing = false,
  onSelectStep,
}: {
  row: Row;
  id: string;
  update: (r: Row, group?: string) => void;
  editing?: boolean;
  onSelectStep: (id: string) => void;
}) {
  const fact = row.blueprint.dependencies.find((d) => d.dependency_id === id)!;
  const steps = row.dataset_task.steps;
  const stepReference = (index: number) => (
    <Anchor component="button" type="button" size="sm" ta="left" onClick={() => onSelectStep(steps[index - 1].step_id)}>
      Step {index} · {steps[index - 1].name}
    </Anchor>
  );
  const set = (fn: (d: typeof fact) => void, group?: string) =>
    update(
      change(row, (r) => fn(r.blueprint.dependencies.find((d) => d.dependency_id === id)!)),
      group,
    );
  if (!editing) return (
    <Stack className="inspector-reading" gap="lg">
      <section aria-label="Memory fact">
        <Text fw={600} size="sm">Memory fact</Text>
        <div className="scenario-markdown"><Markdown>{fact.fact}</Markdown></div>
      </section>
      <section aria-label="Established in">
        <Text fw={600} size="sm" mb="xs">Established in</Text>
        {stepReference(fact.written_in_step_index)}
      </section>
      <section aria-label="Recalled in">
        <Text fw={600} size="sm">Recalled in</Text>
        {fact.read_in_step_indices.length ? (
          <ul>
            {fact.read_in_step_indices.map((index) => (
              <li key={steps[index - 1].step_id}>{stepReference(index)}</li>
            ))}
          </ul>
        ) : <Text size="sm" c="dimmed">Not recalled in any step.</Text>}
      </section>
    </Stack>
  );
  return (
    <Stack>
      <Badge color="orange">Memory fact</Badge>
      <Textarea
        label="Canonical fact"
        description="One precise fact learned earlier and recalled later."
        minRows={6}
        value={fact.fact}
        onChange={(e) =>
          set((d) => {
            d.fact = e.target.value;
          }, `${id}:fact`)
        }
      />
      <Select
        label="Established in"
        value={String(fact.written_in_step_index)}
        data={steps.map((s, i) => ({
          value: String(i + 1),
          label: `${i + 1}. ${s.name}`,
          disabled: fact.read_in_step_indices.some((n) => n <= i + 1),
        }))}
        onChange={(v) =>
          v &&
          set((d) => {
            d.written_in_step_index = Number(v);
          })
        }
      />
      <Text size="sm" fw={500}>
        Recalled in
      </Text>
      {steps.map(
        (s, i) =>
          i + 1 > fact.written_in_step_index && (
            <Checkbox
              key={s.step_id}
              label={`${i + 1}. ${s.name}`}
              checked={fact.read_in_step_indices.includes(i + 1)}
              onChange={(e) =>
                set((d) => {
                  d.read_in_step_indices = e.target.checked
                    ? [...d.read_in_step_indices, i + 1].sort((a, b) => a - b)
                    : d.read_in_step_indices.filter((n) => n !== i + 1);
                })
              }
            />
          ),
      )}
      {!fact.read_in_step_indices.length && (
        <Alert color="yellow">Connect a later reader or delete this fact to finish the task.</Alert>
      )}
      <Text size="xs" c="dimmed">
        Changing readers adds or removes individual memory edges and their probes.
      </Text>
      <Divider />
      <Button
        color="red"
        variant="light"
        onClick={() =>
          update(
            change(row, (r) => {
              r.blueprint.dependencies = r.blueprint.dependencies.filter((d) => d.dependency_id !== id);
            }),
          )
        }
      >
        Delete fact & all its edges
      </Button>
      <Text size="xs" c="dimmed">
        Fact ID <Code>{id}</Code>
      </Text>
    </Stack>
  );
}

export function EnvironmentInspector({
  row,
  catalog,
  domain,
  activeServers,
  errors,
  loading,
  update,
  onPendingChange,
}: {
  row: Row;
  catalog: CatalogServer[];
  domain: string;
  activeServers: string[];
  errors: string[];
  loading: boolean;
  update: (r: Row) => void;
  onPendingChange: (pending: boolean) => void;
}) {
  const active: Record<string, string[] | null> = row.dataset_task.environment
    ? Object.fromEntries(row.dataset_task.environment.mcp_servers.map((s) => [s.name, s.tools ?? null]))
    : Object.fromEntries(activeServers.map((name) => [name, null]));
  const [seed, setSeed] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const pending = seed !== null && text !== JSON.stringify(row.tool_state?.[seed] ?? {}, null, 2);
  useEffect(() => {
    onPendingChange(pending);
    return () => onPendingChange(false);
  }, [pending, onPendingChange]);
  const setServers = (servers: typeof active) => update(setEnvironmentServers(row, servers));
  if (loading)
    return (
      <Text size="sm" c="dimmed">
        Loading tools for this task…
      </Text>
    );
  return (
    <Stack>
      <Alert title="Shared by every step">
        Select servers and tools from{" "}
        {domain ? (
          <>
            the <b>{domain}</b> domain
          </>
        ) : (
          "registered domains"
        )}
        . Retained seed data makes disabling a server reversible. Checks and oracle calls must agree with the
        selection.
      </Alert>
      {!catalog.length && (
        <Alert color="yellow">
          The tool catalog is unavailable. Load custom registrations with VIEWER_DOMAIN_MODULE on the
          development server.
        </Alert>
      )}
      {errors.map((error) => (
        <Alert color="yellow" key={error}>
          {error}
        </Alert>
      ))}
      {catalog.map((server) => (
        <div key={server.name} className="server-card">
          <Group justify="space-between">
            <Checkbox
              label={server.name}
              fw={600}
              checked={server.name in active}
              onChange={(e) => {
                const next = { ...active };
                if (e.target.checked) next[server.name] = null;
                else delete next[server.name];
                setServers(next);
              }}
            />
            <Badge color="gray">{server.tools.length} tools</Badge>
          </Group>
          {server.name in active && (
            <>
              <Checkbox
                mt="md"
                label="Expose all tools"
                checked={active[server.name] === null}
                onChange={(e) => setServers({ ...active, [server.name]: e.target.checked ? null : [] })}
              />
              {active[server.name] !== null && (
                <MultiSelect
                  mt="sm"
                  label="Enabled tools"
                  searchable
                  data={server.tools.map((t) => ({ value: t.name, label: t.name }))}
                  value={active[server.name] ?? []}
                  onChange={(v) => setServers({ ...active, [server.name]: v })}
                />
              )}
              <Button
                mt="md"
                size="xs"
                variant="default"
                onClick={() => {
                  setSeed(server.name);
                  setText(JSON.stringify(row.tool_state?.[server.name] ?? {}, null, 2));
                }}
              >
                Edit initial state
              </Button>
              {!row.tool_state?.[server.name] && (
                <Text c="orange" size="xs" mt={6}>
                  Initial state is required before saving.
                </Text>
              )}
            </>
          )}
        </div>
      ))}
      {seed && (
        <Stack>
          <JsonInput
            label={`${seed} initial state`}
            value={text}
            onChange={setText}
            minRows={10}
            autosize
            maxRows={24}
            formatOnBlur
          />
          <details>
            <summary>State JSON schema</summary>
            <pre>{JSON.stringify(catalog.find((s) => s.name === seed)?.seed_schema, null, 2)}</pre>
          </details>
          <Button
            onClick={() => {
              try {
                const value = JSON.parse(text);
                update(
                  change(row, (r) => {
                    r.tool_state = { ...r.tool_state, [seed]: value };
                  }),
                );
                setSeed(null);
                setError("");
              } catch (e) {
                setError(String(e));
              }
            }}
          >
            Apply initial state JSON
          </Button>
        </Stack>
      )}
      {error && <Alert color="red">{error}</Alert>}
      <Button
        variant="subtle"
        onClick={() =>
          update(
            change(row, (r) => {
              delete r.dataset_task.environment;
            }),
          )
        }
      >
        {domain ? "Restore domain defaults" : "Use dataset state defaults"}
      </Button>
    </Stack>
  );
}
