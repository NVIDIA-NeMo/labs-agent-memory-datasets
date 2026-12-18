/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useMemo, useState } from "react";
import {
  Alert,
  Badge,
  Button,
  Group,
  Paper,
  Select,
  SimpleGrid,
  Stack,
  Table,
  Text,
  Title,
  Tooltip,
} from "@mantine/core";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { summarizeAttempts } from "./attempts";
import { summarizeFacets, summarizeStructure } from "./facets";
import type { RowFilters } from "./filters";
import {
  attemptRows,
  durationSummary,
  percent,
  qualificationSummary,
  qualityGateMetrics,
  record,
  yieldRows,
  type Generation,
  type QualityGateSummary,
} from "./generation";
import { extractJudgeSummaries, judgeColumnForGate } from "./judges";
import type { RunEntry } from "./useRunEntries";

type OverviewQualityGate = QualityGateSummary & { column?: string };

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = seconds % 60;
  if (mins < 60) return `${mins}m ${rem.toFixed(0)}s`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${mins % 60}m`;
}

function shortStageLabel(name: string): string {
  return name.replace(/-generation$/, "").replace(/-construction$/, "").replaceAll("-", " ");
}

function fallbackQualityGates(entries: RunEntry[]): OverviewQualityGate[] {
  const byGate = new Map<
    string,
    {
      label: string;
      column: string;
      accepted: number;
      rejected: number;
      criteria: Map<string, { passed: number; failed: number; invalid: number; sum: number; count: number }>;
    }
  >();
  for (const entry of entries) {
    for (const judge of extractJudgeSummaries(entry)) {
      const gate = byGate.get(judge.column) ?? {
        label: judge.label,
        column: judge.column,
        accepted: 0,
        rejected: 0,
        criteria: new Map(),
      };
      if (judge.status === "failed") gate.rejected++;
      else if (judge.status === "passed") gate.accepted++;
      for (const c of judge.criteria) {
        const stat = gate.criteria.get(c.name) ?? { passed: 0, failed: 0, invalid: 0, sum: 0, count: 0 };
        if (c.passed === true) stat.passed++;
        else if (c.passed === false) stat.failed++;
        else stat.invalid++;
        if (c.score !== null) {
          stat.sum += c.score;
          stat.count++;
        }
        gate.criteria.set(c.name, stat);
      }
      byGate.set(judge.column, gate);
    }
  }
  return [...byGate.values()].map((data) => ({
    gate: data.label,
    column: data.column,
    accepted_count: data.accepted,
    rejected_count: data.rejected,
    evaluated_count: data.accepted + data.rejected,
    criteria: [...data.criteria.entries()].map(([criterion, s]) => ({
      gate: data.label,
      criterion,
      passed_count: s.passed,
      failed_count: s.failed,
      invalid_count: s.invalid,
      evaluated_count: s.passed + s.failed + s.invalid,
      average_score: s.count > 0 ? s.sum / s.count : null,
    })),
  }));
}

export function OverviewView({
  generation,
  entries,
  loading,
  error,
  selectedArtifact,
  onSelectArtifact,
  rawData,
  rawKind,
  onExploreTasks,
}: {
  generation: Generation;
  entries: RunEntry[];
  loading: boolean;
  error: string;
  selectedArtifact: string;
  onSelectArtifact: (path: string) => void;
  rawData: unknown;
  rawKind: string;
  onExploreTasks: (patch?: Partial<RowFilters>) => void;
}) {
  const metrics = record(generation.metadata["metrics.json"]);
  const overall = record(record(metrics.yield_metrics).overall);
  const stages = useMemo(() => yieldRows(generation.metadata), [generation.metadata]);
  const duration = useMemo(() => durationSummary(generation.metadata), [generation.metadata]);
  const { rows: attemptCols, fromMetrics: attemptsFromMetrics } = useMemo(
    () => attemptRows(generation.metadata, summarizeAttempts(entries.map((e) => e.row))),
    [generation.metadata, entries],
  );
  const recordedGates = useMemo(() => qualityGateMetrics(generation.metadata), [generation.metadata]);
  const qualityGates = useMemo<OverviewQualityGate[]>(
    () =>
      recordedGates.length
        ? recordedGates.map((gate) => ({ ...gate, column: judgeColumnForGate(gate.gate) ?? undefined }))
        : fallbackQualityGates(entries),
    [recordedGates, entries],
  );
  const structure = useMemo(() => summarizeStructure(entries), [entries]);
  const facets = useMemo(() => summarizeFacets(entries), [entries]);
  const [showAllFacets, setShowAllFacets] = useState(false);
  const stageNames = useMemo(
    () => new Set(entries.map((entry) => entry.stage).filter(Boolean)),
    [entries],
  );

  const qualificationCounts = useMemo(() => {
    const counts = { accepted: 0, rejected: 0, error: 0, total: 0 };
    for (const entry of entries) {
      const q = qualificationSummary(entry.row);
      if (!q) continue;
      counts.total++;
      if (q.status === "accepted") counts.accepted++;
      else if (q.status === "rejected") counts.rejected++;
      else if (q.status === "error") counts.error++;
    }
    return counts;
  }, [entries]);

  const hasOverallYield = Object.keys(overall).length > 0;
  const totalCandidates = hasOverallYield ? Number(overall.input_count ?? entries.length) : structure.totalRows;
  const acceptedCount = hasOverallYield ? Number(overall.forwarded_count ?? structure.acceptedRows) : structure.acceptedRows;
  const rejectedCount = hasOverallYield ? Number(overall.rejected_count ?? structure.rejectedRows) : structure.rejectedRows;
  const yieldRate = hasOverallYield ? overall.yield_rate : null;

  const funnelData = useMemo(
    () =>
      stages.map((s) => ({
        stage: s.stage,
        label: shortStageLabel(s.stage),
        forwarded: Number(s.forwarded ?? 0),
        rejected: Number(s.rejected ?? 0),
      })),
    [stages],
  );

  const attemptChartData = useMemo(
    () =>
      attemptCols
        .filter((c) => c.average_attempts !== null)
        .map((c) => ({
          column: c.column,
          label: c.column.replaceAll("_", " "),
          average: Number((c.average_attempts ?? 0).toFixed(2)),
        })),
    [attemptCols],
  );

  return (
    <main className="overview-view" aria-label="Dataset overview">
      <div className="overview-container">
        <Stack gap="lg">
          <Group justify="space-between" align="end" wrap="wrap">
            <div>
              <Text className="eyebrow">Run &amp; dataset overview</Text>
              <Title order={2} mt={4}>
                {generation.label}
              </Title>
              <Text size="sm" c="dimmed" mt={2}>
                Aggregate pipeline yield, quality-gate diagnostics, attempt counts, and sampled input coverage.
              </Text>
            </div>
            <Group gap="xs">
              {structure.rejectedRows > 0 && (
                <Button
                  size="sm"
                  variant="light"
                  color="red"
                  onClick={() => onExploreTasks({ outcome: "rejected", stage: "all", criterion: "all" })}
                >
                  Inspect discarded ({structure.rejectedRows})
                </Button>
              )}
              <Button
                size="sm"
                onClick={() =>
                  onExploreTasks({
                    outcome: structure.acceptedRows > 0 ? "successful" : "all",
                    stage: "all",
                    criterion: "all",
                  })
                }
              >
                Explore {structure.acceptedRows > 0 ? `accepted tasks (${structure.acceptedRows})` : `rows (${entries.length})`} →
              </Button>
            </Group>
          </Group>

          {generation.warnings.map((warning, i) => (
            <Alert key={i} color="yellow">
              {warning}
            </Alert>
          ))}
          {error && <Alert color="red">{error}</Alert>}
          {loading && <Text size="sm" c="dimmed">Loading run artifacts…</Text>}

          <SimpleGrid cols={{ base: 2, sm: 3, lg: qualificationCounts.total > 0 ? 6 : 5 }} spacing="md">
            <Paper withBorder p="md" radius="md" className="kpi-card">
              <Text className="eyebrow">{hasOverallYield ? "Run inputs" : "Loaded rows"}</Text>
              <Text className="kpi-value">{totalCandidates}</Text>
              <Text size="xs" c="dimmed">
                {hasOverallYield ? "Recorded in metrics.json" : "From opened artifact"}
              </Text>
            </Paper>

            <Paper
              withBorder
              p="md"
              radius="md"
              className="kpi-card kpi-interactive"
              onClick={() => onExploreTasks({ outcome: "successful" })}
            >
              <Group justify="space-between">
                <Text className="eyebrow">Accepted</Text>
                {yieldRate != null && (
                  <Badge size="xs" color="teal" variant="light">
                    {percent(yieldRate)} yield
                  </Badge>
                )}
              </Group>
              <Text className="kpi-value" c="teal.7">
                {acceptedCount}
              </Text>
              <Text size="xs" c="dimmed">
                Click to browse accepted tasks
              </Text>
            </Paper>

            <Paper
              withBorder
              p="md"
              radius="md"
              className="kpi-card kpi-interactive"
              onClick={() => onExploreTasks({ outcome: "rejected" })}
            >
              <Text className="eyebrow">Discarded</Text>
              <Text className="kpi-value" c={rejectedCount > 0 ? "red.7" : "dimmed"}>
                {rejectedCount}
              </Text>
              <Text size="xs" c="dimmed">
                {structure.rejectedRows > 0 ? `${structure.rejectedRows} inspectable rows` : "None recorded"}
              </Text>
            </Paper>

            <Paper withBorder p="md" radius="md" className="kpi-card">
              <Text className="eyebrow">Duration</Text>
              <Text className="kpi-value">{duration ? formatDuration(duration.total_sec) : "—"}</Text>
              <Text size="xs" c="dimmed">
                {duration
                  ? `Active ${formatDuration(duration.active_sec)} · Reused ${formatDuration(duration.reused_sec)}`
                  : "Not recorded"}
              </Text>
            </Paper>

            <Paper
              withBorder
              p="md"
              radius="md"
              className="kpi-card kpi-interactive"
              onClick={() => onExploreTasks({ outcome: "all", hasTraces: "yes" })}
            >
              <Text className="eyebrow">Traces</Text>
              <Text className="kpi-value">
                {structure.rowsWithTraces}
                <Text span size="sm" c="dimmed" fw={500}>
                  {" "}
                  / {structure.totalRows}
                </Text>
              </Text>
              <Text size="xs" c="dimmed">
                {structure.rowsWithTraces > 0 ? "Rows with trace or reasoning" : "Generate with --trace"}
              </Text>
            </Paper>

            {qualificationCounts.total > 0 && (
              <Paper
                withBorder
                p="md"
                radius="md"
                className="kpi-card kpi-interactive"
                onClick={() => onExploreTasks({ outcome: "all", qualification: "rejected" })}
              >
                <Text className="eyebrow">Qualification</Text>
                <Text className="kpi-value" c="teal.7">
                  {qualificationCounts.accepted}
                  <Text span size="sm" c="dimmed" fw={500}>
                    {" "}
                    / {qualificationCounts.total}
                  </Text>
                </Text>
                <Text size="xs" c="dimmed">
                  {qualificationCounts.rejected} rejected · {qualificationCounts.error} errors
                </Text>
              </Paper>
            )}
          </SimpleGrid>

          {/* Pipeline Funnel & Stage Yield */}
          <Paper withBorder p="lg" radius="md" className="overview-card">
            <Stack gap="md">
              <Group justify="space-between" wrap="wrap">
                <div>
                  <Title order={4}>Pipeline funnel &amp; stage yield</Title>
                  <Text size="sm" c="dimmed">
                    Record flow across generation stages. Click any red rejection count to inspect those discarded rows.
                  </Text>
                </div>
                {hasOverallYield && (
                  <Badge variant="light" color="teal" size="md">
                    Overall yield: {percent(overall.yield_rate)}
                  </Badge>
                )}
              </Group>

              {stages.length ? (
                <>
                  <div className="chart-box" style={{ height: Math.max(180, stages.length * 42 + 40) }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={funnelData} layout="vertical" margin={{ top: 8, right: 24, left: 24, bottom: 8 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e9eef2" />
                        <XAxis type="number" allowDecimals={false} tick={{ fontSize: 12 }} />
                        <YAxis dataKey="label" type="category" width={140} tick={{ fontSize: 12 }} />
                        <RechartsTooltip />
                        <Legend />
                        <Bar dataKey="forwarded" name="Forwarded" stackId="a" fill="#0d9488" radius={[0, 0, 0, 0]} />
                        <Bar dataKey="rejected" name="Rejected" stackId="a" fill="#e03131" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <Table.ScrollContainer minWidth={620}>
                    <Table aria-label="Stage yield" highlightOnHover>
                      <Table.Thead>
                        <Table.Tr>
                          <Table.Th>Stage</Table.Th>
                          <Table.Th>Input</Table.Th>
                          <Table.Th>Forwarded</Table.Th>
                          <Table.Th>Rejected</Table.Th>
                          <Table.Th>Yield</Table.Th>
                          <Table.Th>Duration</Table.Th>
                          <Table.Th>Execution</Table.Th>
                        </Table.Tr>
                      </Table.Thead>
                      <Table.Tbody>
                        {stages.map((s, i) => (
                          <Table.Tr key={i}>
                            <Table.Td fw={500}>{s.stage}</Table.Td>
                            <Table.Td>{String(s.input ?? "—")}</Table.Td>
                            <Table.Td>{String(s.forwarded ?? "—")}</Table.Td>
                            <Table.Td>
                              {Number(s.rejected) > 0 && stageNames.has(s.stage) ? (
                                <Button
                                  variant="subtle"
                                  color="red"
                                  size="compact-sm"
                                  aria-label={`Inspect rejected rows at ${s.stage}`}
                                  onClick={() => onExploreTasks({ outcome: "rejected", stage: s.stage })}
                                >
                                  {String(s.rejected)}
                                </Button>
                              ) : (
                                String(s.rejected ?? "—")
                              )}
                            </Table.Td>
                            <Table.Td>{percent(s.rate)}</Table.Td>
                            <Table.Td>{typeof s.duration === "number" ? formatDuration(s.duration) : "—"}</Table.Td>
                            <Table.Td>
                              {s.execution ? (
                                <Badge
                                  size="xs"
                                  variant="light"
                                  color={
                                    s.execution === "active"
                                      ? "teal"
                                      : s.execution === "reused"
                                        ? "blue"
                                        : "gray"
                                  }
                                >
                                  {s.execution}
                                </Badge>
                              ) : (
                                "—"
                              )}
                            </Table.Td>
                          </Table.Tr>
                        ))}
                      </Table.Tbody>
                    </Table>
                  </Table.ScrollContainer>
                </>
              ) : (
                <Alert color="gray">
                  Yield metrics are unavailable. Row counts describe this artifact only; they do not establish a run
                  yield rate. Open the parent run folder containing metrics.json for full stage yields.
                </Alert>
              )}
            </Stack>
          </Paper>

          {/* Quality Gate & Judge Diagnostics */}
          {qualityGates.length > 0 && (
            <Paper withBorder p="lg" radius="md" className="overview-card">
              <Stack gap="md">
                <Group justify="space-between" wrap="wrap">
                  <div>
                    <Title order={4}>Quality gates &amp; judge criteria</Title>
                    <Text size="sm" c="dimmed">
                      {recordedGates.length
                        ? "Pass/fail breakdown per criterion from metrics.json. Click a failed criterion to inspect failing rows."
                        : "Pass/fail breakdown aggregated across loaded rows. Click a criterion to filter rows."}
                    </Text>
                  </div>
                  <Badge variant="light" color="gray">
                    {qualityGates.length} {qualityGates.length === 1 ? "gate" : "gates"}
                  </Badge>
                </Group>

                <SimpleGrid cols={{ base: 1, lg: qualityGates.length > 1 ? 2 : 1 }} spacing="md">
                  {qualityGates.map((gate) => {
                    const sorted = [...gate.criteria].sort(
                      (a, b) =>
                        b.failed_count + b.invalid_count - (a.failed_count + a.invalid_count) ||
                        a.criterion.localeCompare(b.criterion),
                    );
                    const chartData = sorted.map((c) => ({
                      criterion: c.criterion,
                      label: c.criterion.replaceAll("_", " "),
                      passed: c.passed_count,
                      failed: c.failed_count + c.invalid_count,
                    }));
                    return (
                      <Paper key={gate.gate} withBorder p="md" radius="md" bg="#fbfcfd">
                        <Stack gap="sm">
                          <Group justify="space-between">
                            <Text fw={600} size="sm">
                              {shortStageLabel(gate.gate)}
                            </Text>
                            <Group gap={6}>
                              <Badge size="xs" color="teal" variant="light">
                                {gate.accepted_count} passed
                              </Badge>
                              {gate.rejected_count > 0 && (
                                <Badge size="xs" color="red" variant="light">
                                  {gate.rejected_count} rejected
                                </Badge>
                              )}
                            </Group>
                          </Group>
                          <div style={{ height: Math.max(140, sorted.length * 30 + 28) }}>
                            <ResponsiveContainer width="100%" height="100%">
                              <BarChart data={chartData} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 4 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#eef2f5" />
                                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11 }} />
                                <YAxis dataKey="label" type="category" width={165} tick={{ fontSize: 11 }} />
                                <RechartsTooltip />
                                <Bar dataKey="passed" name="Passed" stackId="q" fill="#12b886" />
                                <Bar dataKey="failed" name="Failed" stackId="q" fill="#fa5252" radius={[0, 3, 3, 0]} />
                              </BarChart>
                            </ResponsiveContainer>
                          </div>
                          <Group gap={6} wrap="wrap">
                            {sorted.map((c) => {
                              const failures = c.failed_count + c.invalid_count;
                              return (
                                <Tooltip
                                  key={c.criterion}
                                  label={`${c.passed_count} passed · ${c.failed_count} failed${c.invalid_count ? ` · ${c.invalid_count} invalid` : ""}${c.average_score != null ? ` · avg ${c.average_score.toFixed(2)}` : ""}`}
                                >
                                  <Button
                                    size="compact-xs"
                                    variant={failures > 0 ? "light" : "subtle"}
                                    color={failures > 0 ? "red" : "teal"}
                                    onClick={() =>
                                      onExploreTasks({
                                        outcome: "all",
                                        criterion: gate.column ? `${gate.column}.${c.criterion}` : c.criterion,
                                        criterionStatus: failures > 0 ? "failed" : "passed",
                                      })
                                    }
                                  >
                                    {c.criterion.replaceAll("_", " ")}: {c.passed_count}/{c.evaluated_count}
                                  </Button>
                                </Tooltip>
                              );
                            })}
                          </Group>
                        </Stack>
                      </Paper>
                    );
                  })}
                </SimpleGrid>
              </Stack>
            </Paper>
          )}

          {/* Generation Attempts + Task Structure */}
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
            <Paper withBorder p="lg" radius="md" className="overview-card">
              <Stack gap="md">
                <Group justify="space-between" wrap="wrap">
                  <div>
                    <Title order={4}>Generation attempts</Title>
                    <Text size="xs" c="dimmed">
                      {attemptsFromMetrics
                        ? "Run artifacts: each column is counted at its first stage, including persisted rejected candidates."
                        : "Loaded rows only: averages describe the currently loaded rows."}
                    </Text>
                  </div>
                  {structure.rowsWithRetries > 0 && (
                    <Button
                      size="compact-xs"
                      variant="light"
                      color="orange"
                      onClick={() => onExploreTasks({ outcome: "all", retries: "retried" })}
                    >
                      Filter retried ({structure.rowsWithRetries})
                    </Button>
                  )}
                </Group>

                {attemptCols.length ? (
                  <>
                    {attemptChartData.length > 0 && (
                      <div style={{ height: Math.max(140, attemptChartData.length * 32 + 28) }}>
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={attemptChartData} layout="vertical" margin={{ top: 4, right: 20, left: 8, bottom: 4 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#eef2f5" />
                            <XAxis type="number" domain={[0, "auto"]} tick={{ fontSize: 11 }} />
                            <YAxis dataKey="label" type="category" width={145} tick={{ fontSize: 11 }} />
                            <RechartsTooltip />
                            <Bar dataKey="average" name="Avg attempts" radius={[0, 4, 4, 0]}>
                              {attemptChartData.map((entry, idx) => (
                                <Cell key={idx} fill={entry.average > 1 ? "#f08c00" : "#0d9488"} />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                    <Table aria-label="Average attempts per column" fz="xs">
                      <Table.Thead>
                        <Table.Tr>
                          <Table.Th>Column</Table.Th>
                          <Table.Th>Stage</Table.Th>
                          <Table.Th>Rows</Table.Th>
                          <Table.Th>Avg attempts</Table.Th>
                        </Table.Tr>
                      </Table.Thead>
                      <Table.Tbody>
                        {attemptCols.map((column) => (
                          <Table.Tr key={column.column}>
                            <Table.Td fw={500}>{column.column}</Table.Td>
                            <Table.Td>{column.stage ?? "—"}</Table.Td>
                            <Table.Td>
                              {column.recorded_count} / {column.row_count}
                            </Table.Td>
                            <Table.Td>
                              {column.average_attempts !== null ? column.average_attempts.toFixed(2) : "—"}
                            </Table.Td>
                          </Table.Tr>
                        ))}
                      </Table.Tbody>
                    </Table>
                  </>
                ) : (
                  <Text size="sm" c="dimmed">
                    Attempt counts are unavailable.
                  </Text>
                )}
              </Stack>
            </Paper>

            <Paper withBorder p="lg" radius="md" className="overview-card">
              <Stack gap="md">
                <div>
                  <Title order={4}>Task structure profile</Title>
                  <Text size="xs" c="dimmed">
                    Structural complexity aggregated across loaded rows with generated tasks, blueprints, or verifiers.
                  </Text>
                </div>
                <SimpleGrid cols={2} spacing="sm">
                  <StatTile
                    label="Steps / task"
                    value={structure.steps ? structure.steps.avg.toFixed(1) : "—"}
                    detail={structure.steps ? `range ${structure.steps.min}–${structure.steps.max}` : "No tasks"}
                  />
                  <StatTile
                    label="Memory facts / task"
                    value={structure.facts ? structure.facts.avg.toFixed(1) : "—"}
                    detail={structure.facts ? `range ${structure.facts.min}–${structure.facts.max}` : "No blueprints"}
                  />
                  <StatTile
                    label="Recalls / fact"
                    value={structure.recallsPerFact ? structure.recallsPerFact.avg.toFixed(2) : "—"}
                    detail={
                      structure.recallsPerFact
                        ? `${structure.recallsPerFact.count} total facts`
                        : "No dependencies"
                    }
                  />
                  <StatTile
                    label="Checks / step"
                    value={structure.checksPerStep ? structure.checksPerStep.avg.toFixed(1) : "—"}
                    detail={
                      structure.toolStateChecks + structure.responseChecks + structure.otherChecks > 0
                        ? [
                            structure.toolStateChecks > 0 ? `${structure.toolStateChecks} tool-state` : null,
                            structure.responseChecks > 0 ? `${structure.responseChecks} response` : null,
                            structure.otherChecks > 0 ? `${structure.otherChecks} other` : null,
                          ]
                            .filter(Boolean)
                            .join(" · ")
                        : "No verifier checks"
                    }
                  />
                  <StatTile
                    label="Oracle calls / step"
                    value={structure.oracleCallsPerStep ? structure.oracleCallsPerStep.avg.toFixed(1) : "—"}
                    detail={
                      structure.oracleCallsPerStep
                        ? `max ${structure.oracleCallsPerStep.max} calls`
                        : "No oracles"
                    }
                  />
                  <StatTile
                    label="Rows needing retries"
                    value={`${structure.rowsWithRetries} / ${structure.totalRows}`}
                    detail={
                      structure.totalRows > 0
                        ? `${((structure.rowsWithRetries / structure.totalRows) * 100).toFixed(0)}% had >1 attempt`
                        : "—"
                    }
                  />
                </SimpleGrid>
              </Stack>
            </Paper>
          </SimpleGrid>

          {/* Sampled Input Distributions & Survivorship */}
          {facets.length > 0 && (
            <Paper withBorder p="lg" radius="md" className="overview-card">
              <Stack gap="md">
                <Group justify="space-between" wrap="wrap">
                  <div>
                    <Title order={4}>Sampled inputs &amp; survivorship</Title>
                    <Text size="sm" c="dimmed">
                      Accepted vs. discarded counts across sampled input columns. Click any value badge to filter Tasks.
                    </Text>
                  </div>
                  {facets.length > 6 && (
                    <Button
                      size="compact-xs"
                      variant="subtle"
                      onClick={() => setShowAllFacets((v) => !v)}
                    >
                      {showAllFacets ? "Show fewer columns" : `Show all ${facets.length} input columns`}
                    </Button>
                  )}
                </Group>
                <SimpleGrid cols={{ base: 1, lg: facets.length > 1 ? 2 : 1 }} spacing="md">
                  {(showAllFacets ? facets : facets.slice(0, 6)).map((facet) => (
                    <Paper key={facet.key} withBorder p="md" radius="md" bg="#fbfcfd">
                      <Stack gap="sm">
                        <Group justify="space-between">
                          <Text fw={600} size="sm">
                            {facet.label}
                          </Text>
                          <Badge size="xs" variant="light" color={facet.isCore ? "teal" : "gray"}>
                            {facet.buckets.length} values
                          </Badge>
                        </Group>
                        <div style={{ height: Math.max(130, Math.min(facet.buckets.length, 8) * 30 + 28) }}>
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart
                              data={facet.buckets.slice(0, 8)}
                              layout="vertical"
                              margin={{ top: 4, right: 16, left: 8, bottom: 4 }}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="#eef2f5" />
                              <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11 }} />
                              <YAxis dataKey="value" type="category" width={150} tick={{ fontSize: 11 }} />
                              <RechartsTooltip />
                              <Bar dataKey="accepted" name="Accepted" stackId="f" fill="#0d9488" />
                              <Bar dataKey="rejected" name="Discarded" stackId="f" fill="#fa5252" />
                              <Bar dataKey="pending" name="Pending" stackId="f" fill="#adb5bd" />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                        <Group gap={6} wrap="wrap">
                          {facet.buckets.slice(0, 10).map((b) => (
                            <Button
                              key={b.value}
                              size="compact-xs"
                              variant="default"
                              onClick={() =>
                                onExploreTasks({
                                  outcome: "all",
                                  facets: { [facet.key]: b.value },
                                })
                              }
                            >
                              {b.value} ({b.accepted}/{b.total})
                            </Button>
                          ))}
                        </Group>
                      </Stack>
                    </Paper>
                  ))}
                </SimpleGrid>
              </Stack>
            </Paper>
          )}

          {/* Raw Run Metadata & Source Files */}
          <Paper withBorder p="md" radius="md">
            <details>
              <summary>Run metadata &amp; source files ({generation.artifacts.length} artifacts)</summary>
              <Stack gap="md" mt="md">
                {generation.id && (
                  <Select
                    label="Inspect specific artifact"
                    description="Switch the row list to a raw stage batch or metadata file."
                    searchable
                    value={selectedArtifact}
                    onChange={(v) => onSelectArtifact(v ?? "")}
                    data={[
                      { value: "", label: "All run outcomes (combined)" },
                      ...generation.artifacts.map((a) => ({ value: a.path, label: a.path })),
                    ]}
                  />
                )}
                {rawKind === "metadata" && <pre>{JSON.stringify(rawData, null, 2)}</pre>}
                {Object.entries(generation.metadata).map(([name, value]) => (
                  <details key={name}>
                    <summary>{name}</summary>
                    <pre>{JSON.stringify(value, null, 2)}</pre>
                  </details>
                ))}
              </Stack>
            </details>
          </Paper>
        </Stack>
      </div>
    </main>
  );
}

function StatTile({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <Paper withBorder p="sm" radius="md" bg="#fbfcfd">
      <Text size="xs" c="dimmed" fw={600}>
        {label}
      </Text>
      <Text fw={700} size="lg" mt={2}>
        {value}
      </Text>
      <Text size="xs" c="dimmed">
        {detail}
      </Text>
    </Paper>
  );
}
