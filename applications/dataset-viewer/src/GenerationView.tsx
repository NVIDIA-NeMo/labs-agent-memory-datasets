/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useState } from "react";
import Markdown from "react-markdown";
import { TaskDescription } from "./TaskDescription";
import { BlueprintDescription } from "./BlueprintDescription";
import { InitialStateView } from "./InitialStateView";
import { VerifierView } from "./VerifierView";
import { TraceButton } from "./TraceModal";
import { componentTraces } from "./traces";
import { rowAttempts, summarizeAttempts } from "./attempts";
import {
  Alert,
  Badge,
  Button,
  Group,
  Select,
  SegmentedControl,
  Stack,
  Table,
  Tabs,
  ThemeIcon,
  Tooltip,
  Text,
  Title,
} from "@mantine/core";
import {
  inspectRows,
  contentStatus,
  outcomeSources,
  percent,
  record,
  rejectionCriteria,
  yieldRows,
  type Inspection,
  type InspectedRow,
} from "./generation";

export function GenerationView({
  inspection,
  artifact,
}: {
  inspection: Inspection;
  artifact: (path: string) => Promise<{ data: unknown; kind: string }>;
}) {
  const { generation } = inspection;
  const [selected, setSelected] = useState("");
  const [entries, setEntries] = useState<InspectedRow[]>(() => inspectRows(inspection.data));
  const [data, setData] = useState<unknown>(inspection.data);
  const [outcome, setOutcome] = useState("all");
  const [stage, setStage] = useState("all");
  const [kind, setKind] = useState("rows");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [index, setIndex] = useState("0");
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    const load = async () => {
      if (selected) {
        const result = await artifact(selected);
        return { ...result, entries: result.kind === "rows" ? inspectRows(result.data, selected) : [] };
      }
      const initial = inspectRows(inspection.data);
      const sources = generation.id ? outcomeSources(generation, initial.length > 0) : [];
      const batches = await Promise.all(
        sources.map(async (source) => {
          const result = await artifact(source);
          return inspectRows(result.data, source);
        }),
      );
      return { data: inspection.data, kind: "rows", entries: [...initial, ...batches.flat()] };
    };
    void load()
      .then((result) => {
        if (!cancelled) {
          setEntries(result.entries);
          setData(result.data);
          setKind(result.kind);
          setIndex("0");
        }
      })
      .catch((e) => {
        if (!cancelled) setError(String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selected, inspection]);
  const matching = useMemo(
    () =>
      entries.flatMap((entry, i) =>
        (outcome === "all" || entry.outcome === outcome) && (stage === "all" || entry.stage === stage)
          ? [i]
          : [],
      ),
    [entries, outcome, stage],
  );
  const activeIndex = matching.includes(Number(index)) ? Number(index) : matching[0];
  const current = entries[activeIndex];
  const currentAttempts = current ? rowAttempts(current.row) : [];
  const stageNames = [...new Set(entries.map((entry) => entry.stage).filter(Boolean))];
  const stages = yieldRows(generation.metadata);
  const metrics = record(generation.metadata["metrics.json"]);
  const overall = record(record(metrics.yield_metrics).overall);
  const storedAttempts = record(metrics.attempt_metrics).columns;
  const attemptColumns = useMemo(
    () =>
      Array.isArray(storedAttempts)
        ? storedAttempts.map(record)
        : summarizeAttempts(entries.map((e) => e.row)),
    [storedAttempts, entries],
  );
  function rowLabel(i: number) {
    const { row: r, outcome, stage } = entries[i];
    return `${i + 1}. ${record(r.dataset_task).title ?? record(r.blueprint).title ?? r.input_id ?? "Generation row"} · ${outcome === "rejected" ? `Rejected at ${stage || "quality gate"}` : outcome === "successful" ? "Successful" : "Stage output"}`;
  }
  return (
    <main className="generation-view" aria-label="Generation inspection">
      <Stack>
        <Group justify="space-between">
          <div>
            <Title order={2}>Generation</Title>
            <Text c="dimmed">{generation.label}</Text>
          </div>
          <Badge variant="light">Read-only artifacts</Badge>
        </Group>
        <Text size="sm">
          Inspect the work behind the dataset. Stage outputs and rejected candidates stay separate from the
          final dataset editor.
        </Text>
        {generation.warnings.map((warning, i) => (
          <Alert key={i} color="yellow">
            {warning}
          </Alert>
        ))}
        {Object.keys(overall).length > 0 && (
          <Group>
            <Badge>Overall yield: {percent(overall.yield_rate)}</Badge>
            <Text size="sm">
              Input: {String(overall.input_count ?? "—")} · Forwarded:{" "}
              {String(overall.forwarded_count ?? "—")} · Rejected: {String(overall.rejected_count ?? "—")}
            </Text>
          </Group>
        )}
        {stages.length ? (
          <Table.ScrollContainer minWidth={650}>
            <Table aria-label="Stage yield">
              <Table.Thead>
                <Table.Tr>
                  {["Stage", "Input", "Forwarded", "Rejected", "Yield", "Duration"].map((h) => (
                    <Table.Th key={h}>{h}</Table.Th>
                  ))}
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {stages.map((s, i) => (
                  <Table.Tr
                    key={i}
                    bg={current?.outcome === "rejected" && current.stage === s.stage ? "red.0" : undefined}
                  >
                    <Table.Td>{s.stage}</Table.Td>
                    <Table.Td>{String(s.input ?? "—")}</Table.Td>
                    <Table.Td>{String(s.forwarded ?? "—")}</Table.Td>
                    <Table.Td>
                      {Number(s.rejected) > 0 && stageNames.includes(s.stage) ? (
                        <Button
                          variant="subtle"
                          color="red"
                          size="compact-sm"
                          aria-label={`Inspect rejected rows at ${s.stage}`}
                          onClick={() => {
                            setSelected("");
                            setStage(s.stage);
                            setOutcome("rejected");
                          }}
                        >
                          {String(s.rejected)}
                        </Button>
                      ) : (
                        String(s.rejected ?? "—")
                      )}
                    </Table.Td>
                    <Table.Td>{percent(s.rate)}</Table.Td>
                    <Table.Td>{typeof s.duration === "number" ? `${s.duration.toFixed(1)}s` : "—"}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        ) : (
          <Alert color="gray">
            Yield metrics are unavailable. Row counts describe this artifact only; they do not establish a run
            yield rate.
          </Alert>
        )}
        <section aria-label="Generation attempts">
          <Title order={3}>Generation attempts</Title>
          <Text size="sm" c="dimmed">
            {Array.isArray(storedAttempts)
              ? "Run artifacts: each column is counted at its first stage, including persisted rejected candidates."
              : "Loaded rows only: these averages describe the current artifact selection."}{" "}
            Counts cover complete column candidates, including initial generation, corrections, and restarts.
            Missing counts are excluded.
          </Text>
          {attemptColumns.length ? (
            <Table aria-label="Average attempts per column">
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Column</Table.Th>
                  <Table.Th>Stage</Table.Th>
                  <Table.Th>Rows with counts</Table.Th>
                  <Table.Th>Average attempts</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {attemptColumns.map((column) => (
                  <Table.Tr key={String(column.column)}>
                    <Table.Td>{String(column.column)}</Table.Td>
                    <Table.Td>{"stage" in column ? String(column.stage) : "—"}</Table.Td>
                    <Table.Td>
                      {String(column.recorded_count)} / {String(column.row_count)}
                    </Table.Td>
                    <Table.Td>
                      {typeof column.average_attempts === "number" ? column.average_attempts.toFixed(2) : "—"}
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          ) : (
            <Text c="dimmed">Attempt counts are unavailable.</Text>
          )}
        </section>
        <Title order={3}>Synthesized rows</Title>
        <Text size="sm" c="dimmed">
          Published rows, rejected candidates, and the latest output for unfinished runs. Select a stage to
          focus on its rejections.
        </Text>
        <Group align="end">
          <Stack gap={4}>
            <Text size="sm" fw={500}>
              Row status
            </Text>
            <SegmentedControl
              aria-label="Row status"
              value={outcome}
              onChange={setOutcome}
              data={[
                { value: "all", label: `All (${entries.length})` },
                {
                  value: "successful",
                  label: `Successful (${entries.filter((e) => e.outcome === "successful").length})`,
                },
                {
                  value: "rejected",
                  label: `Rejected (${entries.filter((e) => e.outcome === "rejected").length})`,
                },
              ]}
            />
          </Stack>
          <Select
            label="Rejection stage"
            value={stage}
            onChange={(v) => setStage(v ?? "all")}
            data={[{ value: "all", label: "All stages" }, ...stageNames.map((s) => ({ value: s, label: s }))]}
          />
        </Group>
        {loading ? (
          <Text>Loading artifact…</Text>
        ) : error ? (
          <Alert color="red">{error}</Alert>
        ) : kind === "metadata" ? (
          <pre>{JSON.stringify(data, null, 2)}</pre>
        ) : (
          <>
            <Select
              label="Generation row"
              searchable
              value={activeIndex === undefined ? null : String(activeIndex)}
              onChange={(v) => setIndex(v ?? "0")}
              data={matching.map((i) => ({ value: String(i), label: rowLabel(i) }))}
              limit={100}
            />
            {!matching.length ? (
              <Text>No rows match these filters.</Text>
            ) : (
              current && (
                <>
                  <Group>
                    <Badge
                      color={
                        current.outcome === "rejected"
                          ? "red"
                          : current.outcome === "successful"
                            ? "teal"
                            : "gray"
                      }
                    >
                      {current.outcome === "rejected"
                        ? `Rejected at ${current.stage || "quality gate"}`
                        : current.outcome === "successful"
                          ? "Successful"
                          : "Stage output — outcome not recorded"}
                    </Badge>
                    <Text size="sm" c="dimmed">
                      {matching.indexOf(activeIndex) + 1} of {matching.length} matching rows
                    </Text>
                  </Group>
                  {current.outcome === "rejected" && <RejectionSummary row={current.row} />}
                  <Group aria-label="Row attempts" gap="xs">
                    <Text size="sm" fw={600}>
                      Row attempts
                    </Text>
                    {currentAttempts.length ? (
                      currentAttempts.map(({ column, attempts }) => (
                        <Badge
                          key={column}
                          variant="light"
                          color={attempts !== null && attempts > 1 ? "orange" : "gray"}
                        >
                          {column}:{" "}
                          {attempts === null
                            ? "unavailable"
                            : `${attempts} ${attempts === 1 ? "attempt" : "attempts"}`}
                        </Badge>
                      ))
                    ) : (
                      <Text size="sm" c="dimmed">
                        Attempt counts are unavailable for this row.
                      </Text>
                    )}
                  </Group>
                  <SynthesizedContent key={`${selected}:${activeIndex}`} entry={current} />
                  <details>
                    <summary>All row fields</summary>
                    <pre>{JSON.stringify(current.row, null, 2)}</pre>
                  </details>
                  <Button
                    variant="subtle"
                    onClick={() =>
                      setIndex(String(matching[(matching.indexOf(activeIndex) + 1) % matching.length]))
                    }
                  >
                    Next row
                  </Button>
                </>
              )
            )}
          </>
        )}
        <details>
          <summary>Run metadata and source files</summary>
          {generation.id && (
            <Select
              label="Generation artifact"
              searchable
              value={selected}
              onChange={(v) => {
                setSelected(v ?? "");
                setStage("all");
                setOutcome("all");
              }}
              data={[
                { value: "", label: "All run outcomes" },
                ...generation.artifacts.map((a) => ({ value: a.path, label: a.path })),
              ]}
            />
          )}
          {Object.entries(generation.metadata).map(([name, value]) => (
            <details key={name}>
              <summary>{name}</summary>
              <pre>{JSON.stringify(value, null, 2)}</pre>
            </details>
          ))}
        </details>
      </Stack>
    </main>
  );
}

function RejectionSummary({ row }: { row: Record<string, unknown> }) {
  const criteria = rejectionCriteria(row);
  return (
    <Alert color="red" title="Why this row was rejected">
      <Stack gap="sm">
        {criteria.length ? (
          criteria.map((criterion, i) => (
            <div key={i}>
              <Text fw={600}>
                {String(criterion.name ?? criterion.column ?? "Quality criterion").replaceAll("_", " ")}
              </Text>
              <Text size="sm">
                Score: {String(criterion.score ?? "unavailable")} · Required:{" "}
                {String(criterion.min_score ?? "unavailable")}
              </Text>
              <Text style={{ whiteSpace: "pre-wrap" }}>
                {String(criterion.explanation ?? "No explanation recorded.")}
              </Text>
            </div>
          ))
        ) : (
          <>
            <Text fw={600}>{String(row.candidate_rejection_reason || "Quality gate rejected this row")}</Text>
            <Text style={{ whiteSpace: "pre-wrap" }}>
              {String(row.candidate_rejection_detail || "No detailed explanation was recorded.")}
            </Text>
          </>
        )}
      </Stack>
    </Alert>
  );
}

function SynthesizedContent({ entry }: { entry: InspectedRow }) {
  const { row } = entry;
  const fields = [
    ["scenario_description", "Scenario"],
    ["blueprint", "Blueprint"],
    ["dataset_task", "Task"],
    ["tool_state", "Initial state"],
    ["verifier", "Verifier"],
  ].filter(([name]) => row[name] != null || componentTraces(row, name).length > 0);
  if (!fields.length)
    return <Alert color="gray">No synthesized content is available for this row yet.</Alert>;
  return (
    <Stack gap="sm">
      <Title order={4}>Synthesized content</Title>
      <Tabs defaultValue={fields[0][0]}>
        <Tabs.List>
          {fields.map(([name, label]) => {
            const status = contentStatus(entry, name);
            return (
              <Tabs.Tab
                key={name}
                value={name}
                aria-label={`${label} — ${status}`}
                rightSection={
                  <Tooltip label={`${label}: ${status}`}>
                    <ThemeIcon
                      size={18}
                      radius="xl"
                      variant="light"
                      color={status === "Accepted" ? "green" : status === "Rejected" ? "red" : "gray"}
                      aria-hidden="true"
                    >
                      {status === "Accepted" ? "✓" : status === "Rejected" ? "×" : "—"}
                    </ThemeIcon>
                  </Tooltip>
                }
              >
                {label}
              </Tabs.Tab>
            );
          })}
        </Tabs.List>
        {fields.map(([name, label]) => (
          <Tabs.Panel key={name} value={name} pt="md">
            <TraceButton row={row} component={name} label={label} />
            {row[name] == null ? (
              <Text c="dimmed">No {label.toLowerCase()} output is recorded.</Text>
            ) : name === "scenario_description" && typeof row[name] === "string" ? (
              <div className="scenario-markdown">
                <Markdown>{row[name]}</Markdown>
              </div>
            ) : name === "dataset_task" ? (
              <TaskDescription entry={entry} />
            ) : name === "blueprint" ? (
              <BlueprintDescription entry={entry} />
            ) : name === "tool_state" ? (
              <InitialStateView state={row[name]} />
            ) : name === "verifier" ? (
              <VerifierView entry={entry} />
            ) : (
              <Alert color="gray">
                This content is not in the expected format. Its original value is available in All row fields.
              </Alert>
            )}
          </Tabs.Panel>
        ))}
      </Tabs>
    </Stack>
  );
}
