/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useState } from "react";
import Markdown from "react-markdown";
import {
  Accordion,
  Alert,
  Anchor,
  Badge,
  Button,
  Code,
  CopyButton,
  Group,
  Paper,
  SegmentedControl,
  Stack,
  Table,
  Tabs,
  Text,
  Title,
} from "@mantine/core";
import { attemptCount, rowAttempts } from "./attempts";
import { extractRowInputs } from "./facets";
import { Graph, type Selection } from "./Graph";
import { InitialStateView } from "./InitialStateView";
import { JudgeFeedbackView } from "./JudgeFeedbackView";
import { QualificationView } from "./QualificationView";
import { TraceDrawer } from "./TraceDrawer";
import { CompletionCheck, MemoryProbe } from "./VerificationDetails";
import {
  contentStatus,
  PIPELINE_STAGES,
  qualificationSummary,
  record,
  rejectionCriteria,
  rowIdentifier,
  rowTitle,
  type Generation,
  type RecordRow,
} from "./generation";
import { allJudgeStepMentions, extractJudgeSummaries } from "./judges";
import { rowSchema, type Row } from "./model";
import { allRowTraces, rowReasoningContents } from "./traces";
import { oracleArguments, verifierPlan, verifierRecords } from "./verifierPlan";
import type { RunEntry } from "./useRunEntries";

interface StoryboardStepItem {
  id: string;
  stepNumber: number;
  name: string;
  stepIdCode: string | null;
  taskStep?: RecordRow;
  brief?: RecordRow;
  verifierStep?: RecordRow;
  unmatchedVerifier: boolean;
}

const SAFE_MARKDOWN_COMPONENTS = {
  img: ({ alt }: { alt?: string }) => <span>{alt ? `[Image: ${alt}]` : "[Image omitted]"}</span>,
};

function SafeMarkdown({ children }: { children: string }) {
  return <Markdown components={SAFE_MARKDOWN_COMPONENTS}>{children}</Markdown>;
}

function defaultTabForRow(row: RecordRow): string {
  const hasMain =
    typeof row.scenario_description === "string" ||
    row.blueprint != null ||
    row.dataset_task != null ||
    row.verifier != null;
  if (!hasMain && row.tool_state != null) return "state";
  return "structure";
}

export function TaskDetailView({
  entry,
  entryIndex,
  filteredPosition,
  filteredTotal,
  generation,
  artifact,
  onBack,
  onPrev,
  onNext,
}: {
  entry: RunEntry;
  entryIndex: number;
  filteredPosition: number;
  filteredTotal: number;
  generation: Generation;
  artifact: (path: string) => Promise<{ data: unknown; kind: string }>;
  onBack: () => void;
  onPrev: () => void;
  onNext: () => void;
}) {
  const { row } = entry;
  const parsedRow: Row | null = useMemo(() => {
    const res = rowSchema.safeParse(row);
    return res.success ? res.data : null;
  }, [row]);

  const [activeTab, setActiveTab] = useState<string>(() => defaultTabForRow(entry.row));
  const [mapMode, setMapMode] = useState<"graph" | "matrix">("graph");
  const [scenarioExpanded, setScenarioExpanded] = useState(false);
  const [domainInputsOpen, setDomainInputsOpen] = useState(false);
  const [traceState, setTraceState] = useState<{
    opened: boolean;
    component?: string;
    column?: string;
  }>({ opened: false });

  const taskSteps = useMemo(() => {
    const rawSteps = record(row.dataset_task).steps;
    if (Array.isArray(rawSteps) && rawSteps.length) return rawSteps.map(record);
    return [];
  }, [row]);

  const blueprint = record(row.blueprint);
  const briefs = useMemo(
    () => (Array.isArray(blueprint.step_briefs) ? blueprint.step_briefs.map(record) : []),
    [blueprint],
  );
  const dependencies = useMemo(
    () => (Array.isArray(blueprint.dependencies) ? blueprint.dependencies.map(record) : []),
    [blueprint],
  );
  const plan = useMemo(() => verifierPlan(row), [row]);

  const storyboardSteps = useMemo<StoryboardStepItem[]>(() => {
    const baseCount = Math.max(taskSteps.length, briefs.length);
    const matchedPlanIndices = new Set<number>();
    const items: StoryboardStepItem[] = [];

    for (let i = 0; i < baseCount; i++) {
      const stepNum = i + 1;
      const taskStep = taskSteps[i];
      const brief = briefs[i];
      const stepId = taskStep ? String(taskStep.step_id ?? `step-${stepNum}`) : `brief-${stepNum}`;
      const matchIdx = plan.steps.findIndex((p, idx) => {
        if (matchedPlanIndices.has(idx)) return false;
        if (taskStep && p.id && p.id === String(taskStep.step_id)) return true;
        return p.number === stepNum;
      });
      if (matchIdx >= 0) matchedPlanIndices.add(matchIdx);
      const matchedPlan = matchIdx >= 0 ? plan.steps[matchIdx] : undefined;
      const name = taskStep
        ? String(taskStep.name ?? `Step ${stepNum}`)
        : typeof brief?.summary === "string" && brief.summary.trim()
          ? brief.summary.trim()
          : `Blueprint step ${stepNum}`;
      items.push({
        id: stepId,
        stepNumber: stepNum,
        name,
        stepIdCode: taskStep?.step_id != null ? String(taskStep.step_id) : null,
        taskStep,
        brief,
        verifierStep: matchedPlan?.step,
        unmatchedVerifier: false,
      });
    }

    plan.steps.forEach((p, idx) => {
      if (matchedPlanIndices.has(idx)) return;
      const stepNumber = p.number ?? items.length + 1;
      const id = p.id ? `verifier:${p.id}` : `verifier-${idx + 1}`;
      items.push({
        id,
        stepNumber,
        name: p.title || (p.id ? `Verifier step ${p.id}` : `Verifier step ${stepNumber}`),
        stepIdCode: p.id || null,
        verifierStep: p.step,
        unmatchedVerifier: baseCount > 0,
      });
    });

    return items;
  }, [taskSteps, briefs, plan]);

  const [selected, setSelected] = useState<Selection | null>(() =>
    storyboardSteps[0] ? { kind: "step", id: storyboardSteps[0].id } : null,
  );

  useEffect(() => {
    setScenarioExpanded(false);
    setDomainInputsOpen(false);
    setActiveTab(defaultTabForRow(row));
    setSelected(storyboardSteps[0] ? { kind: "step", id: storyboardSteps[0].id } : null);
  }, [entryIndex]);

  // Keyboard navigation ([ / ] for previous / next task)
  useEffect(() => {
    const fn = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        (e.target as HTMLElement)?.isContentEditable
      )
        return;
      if (e.key === "[" && filteredTotal > 1) {
        e.preventDefault();
        onPrev();
      } else if (e.key === "]" && filteredTotal > 1) {
        e.preventDefault();
        onNext();
      }
    };
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, [filteredTotal, onPrev, onNext]);

  const title = rowTitle(row, entryIndex);
  const id = rowIdentifier(row, entryIndex);
  const { core: coreInputs, domain: domainInputs } = useMemo(() => extractRowInputs(row), [row]);
  const judges = useMemo(() => extractJudgeSummaries(entry), [entry]);
  const judgeMentions = useMemo(() => allJudgeStepMentions(entry), [entry]);
  const flaggedSteps = useMemo(() => {
    const set = new Set<number>();
    for (const [stepNum, list] of judgeMentions.entries()) {
      if (list.some((m) => m.passed === false)) set.add(stepNum);
    }
    return set;
  }, [judgeMentions]);

  const traceGroups = useMemo(() => allRowTraces(row), [row]);
  const reasoningItems = useMemo(() => rowReasoningContents(row), [row]);
  const totalTraceCount =
    traceGroups.reduce((sum, g) => sum + g.traces.length, 0) + reasoningItems.length;

  const qual = useMemo(() => qualificationSummary(row), [row]);
  const hasReportArtifact = Boolean(
    qual?.report && generation.artifacts.some((a) => a.path === qual.report),
  );
  const attempts = useMemo(() => rowAttempts(row), [row]);
  const rejectedCriteria = useMemo(() => rejectionCriteria(row), [row]);

  const totalJudgeCriteria = judges.reduce((s, j) => s + j.totalCount, 0);
  const failedJudgeCriteria = judges.reduce((s, j) => s + j.failedCount, 0);
  const passedJudgeCriteria = judges.reduce((s, j) => s + j.passedCount, 0);

  const openTrace = (component?: string, column?: string) => {
    setTraceState({ opened: true, component, column });
  };

  const selectStepByNumber = (stepNumber: number) => {
    setActiveTab("structure");
    const target = storyboardSteps.find((s) => s.stepNumber === stepNumber) ?? storyboardSteps[stepNumber - 1];
    if (target) setSelected({ kind: "step", id: target.id });
  };

  const activeStoryboardStep = useMemo(() => {
    if (selected?.kind === "step") {
      const match = storyboardSteps.find((s) => s.id === selected.id);
      if (match) return match;
    }
    return storyboardSteps[0] ?? null;
  }, [selected, storyboardSteps]);

  const selectedFact = useMemo(() => {
    if (selected?.kind !== "fact") return null;
    return dependencies.find((d) => String(d.dependency_id) === selected.id) ?? null;
  }, [selected, dependencies]);

  const scenarioText = typeof row.scenario_description === "string" ? row.scenario_description : "";
  const scenarioIsLong = scenarioText.length > 420 || scenarioText.split("\n").length > 6;
  const baseStepCount = Math.max(taskSteps.length, briefs.length);

  return (
    <div className="task-detail-page">
      {/* Sticky full-width Task Header */}
      <div className="task-detail-header">
        <div className="task-detail-header-inner">
          <Group justify="space-between" align="center" wrap="wrap" gap="sm">
            <Group gap="sm" wrap="wrap" style={{ minWidth: 0 }}>
              <Button size="xs" variant="subtle" onClick={onBack}>
                ← Tasks ({filteredTotal})
              </Button>
              <Badge
                size="sm"
                variant="light"
                color={
                  entry.outcome === "successful"
                    ? "teal"
                    : entry.outcome === "rejected"
                      ? "red"
                      : "gray"
                }
              >
                {entry.outcome === "successful"
                  ? "✓ Accepted"
                  : entry.outcome === "rejected"
                    ? `× Discarded${entry.stage ? ` · ${entry.stage}` : ""}`
                    : "Stage output"}
              </Badge>
              <Title order={3} style={{ letterSpacing: "-0.3px" }}>
                {title}
              </Title>
              <Text size="xs" c="dimmed" ff="monospace">
                #{entryIndex + 1} · {id}
              </Text>
            </Group>

            <Group gap="xs" wrap="wrap">
              {filteredTotal > 1 && (
                <Group gap={4} wrap="nowrap">
                  <Button size="xs" variant="default" onClick={onPrev} title="Previous task ([)">
                    ← Prev
                  </Button>
                  <Text size="xs" c="dimmed" px={4}>
                    {filteredPosition + 1} / {filteredTotal}
                  </Text>
                  <Button size="xs" variant="default" onClick={onNext} title="Next task (])">
                    Next →
                  </Button>
                </Group>
              )}
              {totalTraceCount > 0 && (
                <Button
                  size="xs"
                  variant="light"
                  color="blue"
                  aria-label={`View traces (${totalTraceCount})`}
                  onClick={() => openTrace()}
                >
                  Traces ({totalTraceCount})
                </Button>
              )}
            </Group>
          </Group>

          {/* Compact Pipeline Stage Ribbon */}
          <Group gap={6} mt="sm" wrap="wrap" aria-label="Pipeline stages">
            {PIPELINE_STAGES.map((stage) => {
              const hasValue = row[stage.key] != null;
              const status = hasValue ? contentStatus(entry, stage.key) : "Not assessed";
              const stageAttempts = stage.attemptColumns
                .map((col) => attemptCount(row[`${col}__attempts`]))
                .filter((n): n is number => n !== null);
              const att = stageAttempts.length ? Math.max(...stageAttempts) : null;
              const stageJudge = judges.find((j) => j.component === stage.key);
              const color =
                status === "Rejected"
                  ? "red"
                  : status === "Accepted"
                    ? "teal"
                    : "gray";
              return (
                <Button
                  key={stage.key}
                  size="compact-xs"
                  variant={hasValue ? "light" : "subtle"}
                  color={color}
                  onClick={() => {
                    if (stage.tab === "state" && hasValue) setActiveTab("state");
                    else if (stageJudge && status === "Rejected") setActiveTab("judges");
                    else setActiveTab(stage.tab);
                  }}
                >
                  {stage.label}{" "}
                  {status === "Accepted" ? "✓" : status === "Rejected" ? "×" : hasValue ? "·" : "—"}
                  {stageJudge ? ` ${stageJudge.passedCount}/${stageJudge.totalCount}` : ""}
                  {att !== null && att > 1 ? ` · ${att}×` : ""}
                </Button>
              );
            })}
            {qual && (
              <Button
                size="compact-xs"
                variant="light"
                color={
                  qual.status === "accepted" ? "teal" : qual.status === "rejected" ? "red" : "orange"
                }
                onClick={() => setActiveTab("qualification")}
              >
                Qualification: {qual.status}
              </Button>
            )}
          </Group>
        </div>

        <Tabs
          value={activeTab}
          onChange={(v) => v && setActiveTab(v)}
          className="task-detail-tabs"
        >
          <Tabs.List aria-label="Task inspection tabs">
            <Tabs.Tab value="structure">Overview &amp; Steps</Tabs.Tab>
            <Tabs.Tab value="state" disabled={row.tool_state == null}>
              Initial State
            </Tabs.Tab>
            <Tabs.Tab value="judges">
              Judge Feedback
              {totalJudgeCriteria > 0 && (
                <Badge
                  size="xs"
                  ml={6}
                  variant="light"
                  color={failedJudgeCriteria > 0 ? "red" : "teal"}
                >
                  {failedJudgeCriteria > 0
                    ? `${failedJudgeCriteria} failed`
                    : `${passedJudgeCriteria}/${totalJudgeCriteria}`}
                </Badge>
              )}
            </Tabs.Tab>
            {qual && <Tabs.Tab value="qualification">Qualification</Tabs.Tab>}
            <Tabs.Tab value="raw">Raw JSON</Tabs.Tab>
          </Tabs.List>
        </Tabs>
      </div>

      {/* Main full-width scrollable body */}
      <main className="task-detail-body" aria-label="Task detail">
        <div className="task-detail-container">
          {activeTab === "structure" && (
            <Stack gap="lg">
              {/* Rejection banner if discarded */}
              {entry.outcome === "rejected" && (
                <Alert
                  color="red"
                  title={`Discarded at ${entry.stage || "quality gate"}`}
                  variant="light"
                >
                  <Stack gap="xs">
                    {rejectedCriteria.length ? (
                      rejectedCriteria.map((c, i) => (
                        <div key={i}>
                          <Text size="sm" fw={600}>
                            {String(c.name ?? c.column ?? "Criterion").replaceAll("_", " ")}{" "}
                            <Text span size="xs" c="dimmed" fw={400}>
                              (Score: {String(c.score ?? "—")} · Required: {String(c.min_score ?? "—")})
                            </Text>
                          </Text>
                          <Text size="sm" style={{ whiteSpace: "pre-wrap" }}>
                            {String(c.explanation ?? c.error ?? "No explanation recorded.")}
                          </Text>
                        </div>
                      ))
                    ) : (
                      <Text size="sm" style={{ whiteSpace: "pre-wrap" }}>
                        {String(
                          row.candidate_rejection_detail ??
                            row.candidate_rejection_reason ??
                            "Quality gate rejected this candidate.",
                        )}
                      </Text>
                    )}
                    <Group gap="xs" mt={4}>
                      {[...flaggedSteps].sort((a, b) => a - b).map((stepNum) => (
                        <Button
                          key={stepNum}
                          size="compact-xs"
                          variant="light"
                          color="red"
                          onClick={() => selectStepByNumber(stepNum)}
                        >
                          Jump to Step {stepNum}
                        </Button>
                      ))}
                      <Button
                        size="compact-xs"
                        variant="subtle"
                        color="red"
                        onClick={() => setActiveTab("judges")}
                      >
                        View full judge feedback →
                      </Button>
                    </Group>
                  </Stack>
                </Alert>
              )}

              {/* Context Strip: Sampled Inputs + Scenario */}
              {(coreInputs.length > 0 || domainInputs.length > 0 || scenarioText) && (
                <div className="context-grid">
                  {(coreInputs.length > 0 || domainInputs.length > 0) && (
                    <Paper withBorder p="md" radius="md" bg="white">
                      <Stack gap="xs">
                        <Group justify="space-between">
                          <Text className="eyebrow">Sampled inputs</Text>
                          {domainInputs.length > 0 && (
                            <Button
                              size="compact-xs"
                              variant="subtle"
                              onClick={() => setDomainInputsOpen((v) => !v)}
                            >
                              {domainInputsOpen
                                ? "Hide domain inputs"
                                : `+ ${domainInputs.length} domain fields`}
                            </Button>
                          )}
                        </Group>
                        <Group gap="xs" wrap="wrap">
                          {coreInputs.map((item) => (
                            <Badge key={item.key} variant="light" color="teal" size="sm">
                              {item.label}: {item.value.replaceAll("_", " ")}
                            </Badge>
                          ))}
                          {!coreInputs.length &&
                            domainInputs.slice(0, 3).map((item) => (
                              <Badge key={item.key} variant="light" color="gray" size="sm">
                                {item.label}: {item.value}
                              </Badge>
                            ))}
                        </Group>
                        {domainInputsOpen && domainInputs.length > 0 && (
                          <dl className="domain-inputs-list">
                            {domainInputs.map((item) => (
                              <div key={item.key}>
                                <dt>{item.label}</dt>
                                <dd>{item.value}</dd>
                              </div>
                            ))}
                          </dl>
                        )}
                      </Stack>
                    </Paper>
                  )}

                  {scenarioText && (
                    <Paper withBorder p="md" radius="md" bg="white">
                      <Stack gap="xs">
                        <Group justify="space-between" wrap="wrap">
                          <Text className="eyebrow">Scenario narrative</Text>
                          <Group gap={6}>
                            {judges.find((j) => j.component === "scenario_description") && (
                              <Button
                                size="compact-xs"
                                variant="subtle"
                                color={
                                  judges.find((j) => j.component === "scenario_description")!.status === "failed"
                                    ? "red"
                                    : "teal"
                                }
                                onClick={() => setActiveTab("judges")}
                              >
                                Judge {judges.find((j) => j.component === "scenario_description")!.passedCount}/
                                {judges.find((j) => j.component === "scenario_description")!.totalCount}
                              </Button>
                            )}
                            {traceGroups.some((g) => g.component === "scenario_description") && (
                              <Button
                                size="compact-xs"
                                variant="subtle"
                                onClick={() => openTrace("scenario_description")}
                              >
                                Trace
                              </Button>
                            )}
                          </Group>
                        </Group>
                        <div
                          className={`scenario-markdown ${
                            scenarioIsLong && !scenarioExpanded ? "scenario-clamped" : ""
                          }`}
                        >
                          <SafeMarkdown>{scenarioText}</SafeMarkdown>
                        </div>
                        {scenarioIsLong && (
                          <Button
                            size="compact-xs"
                            variant="subtle"
                            w="fit-content"
                            onClick={() => setScenarioExpanded((v) => !v)}
                          >
                            {scenarioExpanded ? "Collapse scenario" : "Show full scenario"}
                          </Button>
                        )}
                      </Stack>
                    </Paper>
                  )}
                </div>
              )}

              {/* High-Level Structure Map (Fact-Flow Graph / Dependency Matrix) */}
              {(parsedRow || dependencies.length > 0) && (
                <Paper withBorder radius="md" bg="white" style={{ overflow: "hidden" }}>
                  <Group
                    justify="space-between"
                    px="md"
                    py="sm"
                    style={{ borderBottom: "1px solid #e5e9ed" }}
                    wrap="wrap"
                    gap="xs"
                  >
                    <Group gap="sm">
                      <Text className="eyebrow">Task structure &amp; memory flow</Text>
                      <Badge size="xs" variant="light" color="teal">
                        {baseStepCount} steps
                      </Badge>
                      <Badge size="xs" variant="light" color="orange">
                        {dependencies.length} facts
                      </Badge>
                      <Badge size="xs" variant="light" color="gray">
                        {dependencies.reduce(
                          (n, d) =>
                            n + (Array.isArray(d.read_in_step_indices) ? d.read_in_step_indices.length : 0),
                          0,
                        )}{" "}
                        recalls
                      </Badge>
                    </Group>
                    {parsedRow && (
                      <SegmentedControl
                        size="xs"
                        value={mapMode}
                        onChange={(v) => setMapMode(v as "graph" | "matrix")}
                        data={[
                          { value: "graph", label: "Fact-flow graph" },
                          { value: "matrix", label: "Dependency matrix" },
                        ]}
                      />
                    )}
                  </Group>

                  {parsedRow && mapMode === "graph" ? (
                    <div className="task-graph-box">
                      <Graph
                        key={`${parsedRow.dataset_task.task_id}:${entryIndex}`}
                        row={parsedRow}
                        selected={selected}
                        onSelect={setSelected}
                        flaggedSteps={flaggedSteps}
                      />
                    </div>
                  ) : (
                    <div style={{ padding: 16 }}>
                      <DependencyMatrix
                        dependencies={dependencies}
                        stepCount={baseStepCount}
                        taskSteps={taskSteps}
                        onSelectStep={selectStepByNumber}
                        onSelectFact={(factId) => setSelected({ kind: "fact", id: factId })}
                      />
                    </div>
                  )}
                </Paper>
              )}

              {/* Unified Step Storyboard (Master-Detail with Progressive Disclosure) */}
              {storyboardSteps.length > 0 ? (
                <div className="storyboard-layout">
                  <Paper withBorder p="sm" radius="md" bg="white" className="storyboard-rail">
                    <Stack gap="xs">
                      <Group justify="space-between" px={4}>
                        <Text className="eyebrow">Step sequence</Text>
                        <Badge size="xs" variant="light" color="gray">
                          {storyboardSteps.length}
                        </Badge>
                      </Group>
                      <div className="storyboard-step-list">
                        {storyboardSteps.map((item, i) => {
                          const writes = Array.isArray(item.brief?.write_dependency_ids)
                            ? (item.brief.write_dependency_ids as unknown[]).length
                            : 0;
                          const reads = Array.isArray(item.brief?.read_dependency_ids)
                            ? (item.brief.read_dependency_ids as unknown[]).length
                            : 0;
                          const verifierCheckCount = verifierRecords(item.verifierStep?.checks).length;
                          const isActive =
                            selected?.kind === "step"
                              ? selected.id === item.id
                              : selected === null && i === 0;
                          const hasFailMention = !item.unmatchedVerifier && flaggedSteps.has(item.stepNumber);
                          const hasAnyMention =
                            !item.unmatchedVerifier && (judgeMentions.get(item.stepNumber)?.length ?? 0) > 0;

                          return (
                            <div
                              key={item.id}
                              className={`step-item ${isActive ? "active" : ""} ${
                                hasFailMention ? "step-item-flagged" : ""
                              }`}
                            >
                              <button
                                type="button"
                                className="step-select"
                                onClick={() => setSelected({ kind: "step", id: item.id })}
                              >
                                <span className="step-number">
                                  {String(item.stepNumber).padStart(2, "0")}
                                </span>
                                <span style={{ flex: 1, minWidth: 0 }}>
                                  {item.name}
                                  <small>
                                    {item.taskStep || item.brief
                                      ? `${reads} reads · ${writes} writes`
                                      : `${verifierCheckCount} ${verifierCheckCount === 1 ? "check" : "checks"}${
                                          item.unmatchedVerifier ? " · Verifier only" : ""
                                        }`}
                                    {hasFailMention
                                      ? " · Judge flagged"
                                      : hasAnyMention
                                        ? " · Judge note"
                                        : ""}
                                  </small>
                                </span>
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    </Stack>
                  </Paper>

                  {/* Right detail pane: Fact inspector OR Selected Step storyboard */}
                  <Paper withBorder p="lg" radius="md" bg="white" className="storyboard-detail">
                    {selectedFact ? (
                      <FactReadPane
                        fact={selectedFact}
                        taskSteps={taskSteps}
                        onSelectStep={selectStepByNumber}
                      />
                    ) : activeStoryboardStep ? (
                      <StepStoryboardPane
                        item={activeStoryboardStep}
                        dependencies={dependencies}
                        mentions={
                          activeStoryboardStep.unmatchedVerifier
                            ? []
                            : (judgeMentions.get(activeStoryboardStep.stepNumber) ?? [])
                        }
                        taskSteps={taskSteps}
                        onSelectStep={selectStepByNumber}
                        onOpenJudges={() => setActiveTab("judges")}
                        onOpenTrace={openTrace}
                        hasTaskTrace={traceGroups.some((g) => g.component === "dataset_task")}
                        hasVerifierTrace={traceGroups.some((g) => g.component === "verifier")}
                      />
                    ) : null}
                  </Paper>
                </div>
              ) : (
                !scenarioText && (
                  <Alert color="gray">
                    No blueprint, task, or verifier steps are recorded on this row yet. Check Initial State, Judge Feedback, or Raw JSON.
                  </Alert>
                )
              )}
            </Stack>
          )}

          {activeTab === "state" && (
            <Stack gap="lg">
              {traceGroups.some((g) => g.component === "tool_state") && (
                <Group justify="flex-end">
                  <Button
                    size="xs"
                    variant="light"
                    color="blue"
                    onClick={() => openTrace("tool_state")}
                  >
                    Open initial state traces
                  </Button>
                </Group>
              )}
              {row.tool_state != null ? (
                <InitialStateView state={row.tool_state} />
              ) : (
                <Alert color="gray">No initial tool state is recorded for this row.</Alert>
              )}
            </Stack>
          )}

          {activeTab === "judges" && (
            <JudgeFeedbackView
              entry={entry}
              onJumpToStep={selectStepByNumber}
              onOpenTrace={openTrace}
            />
          )}

          {activeTab === "qualification" && (
            <QualificationView
              row={row}
              artifact={artifact}
              hasReportArtifact={hasReportArtifact}
            />
          )}

          {activeTab === "raw" && (
            <Stack gap="md">
              {attempts.length > 0 && (
                <Paper withBorder p="md" radius="md" bg="white">
                  <Group gap="xs" wrap="wrap" aria-label="Row attempts">
                    <Text size="sm" fw={600}>
                      Row attempts
                    </Text>
                    {attempts.map(({ column, attempts: count }) => (
                      <Badge
                        key={column}
                        variant="light"
                        color={count !== null && count > 1 ? "orange" : "gray"}
                      >
                        {column}:{" "}
                        {count === null
                          ? "unavailable"
                          : `${count} ${count === 1 ? "attempt" : "attempts"}`}
                      </Badge>
                    ))}
                  </Group>
                </Paper>
              )}
              <Paper withBorder p="md" radius="md" bg="white">
                <Group justify="space-between" mb="sm">
                  <Text fw={600} size="sm">
                    Complete row JSON
                  </Text>
                  <CopyButton value={JSON.stringify(row, null, 2)}>
                    {({ copied, copy }) => (
                      <Button size="compact-xs" variant="default" onClick={copy}>
                        {copied ? "Copied" : "Copy JSON"}
                      </Button>
                    )}
                  </CopyButton>
                </Group>
                <pre>{JSON.stringify(row, null, 2)}</pre>
              </Paper>
            </Stack>
          )}
        </div>
      </main>

      <TraceDrawer
        row={row}
        opened={traceState.opened}
        onClose={() => setTraceState((prev) => ({ ...prev, opened: false }))}
        initialComponent={traceState.component}
        initialColumn={traceState.column}
      />
    </div>
  );
}

function DependencyMatrix({
  dependencies,
  stepCount,
  taskSteps,
  onSelectStep,
  onSelectFact,
}: {
  dependencies: RecordRow[];
  stepCount: number;
  taskSteps: RecordRow[];
  onSelectStep: (n: number) => void;
  onSelectFact: (id: string) => void;
}) {
  if (!dependencies.length) {
    return (
      <Text size="sm" c="dimmed">
        No memory dependencies are recorded for this task.
      </Text>
    );
  }
  return (
    <Table.ScrollContainer minWidth={560}>
      <Table aria-label="Memory dependency matrix" fz="xs" highlightOnHover>
        <Table.Thead>
          <Table.Tr>
            <Table.Th miw={260}>Canonical memory fact</Table.Th>
            {Array.from({ length: stepCount }, (_, i) => (
              <Table.Th key={i} ta="center">
                <Anchor
                  component="button"
                  type="button"
                  size="xs"
                  fw={600}
                  onClick={() => onSelectStep(i + 1)}
                >
                  S{i + 1}
                  {taskSteps[i]?.name ? ` · ${String(taskSteps[i].name).slice(0, 14)}` : ""}
                </Anchor>
              </Table.Th>
            ))}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {dependencies.map((dep, idx) => {
            const writer = Number(dep.written_in_step_index);
            const readers = new Set(
              Array.isArray(dep.read_in_step_indices)
                ? dep.read_in_step_indices.map(Number)
                : [],
            );
            const depId = String(dep.dependency_id ?? idx);
            return (
              <Table.Tr
                key={depId}
                style={{ cursor: "pointer" }}
                onClick={() => onSelectFact(depId)}
              >
                <Table.Td>
                  <button
                    type="button"
                    className="matrix-fact-button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectFact(depId);
                    }}
                  >
                    {String(dep.fact ?? "")}
                  </button>
                </Table.Td>
                {Array.from({ length: stepCount }, (_, i) => {
                  const num = i + 1;
                  const isWriter = writer === num;
                  const isReader = readers.has(num);
                  return (
                    <Table.Td key={num} ta="center">
                      {isWriter ? (
                        <Badge size="xs" color="teal" variant="light">
                          Establishes
                        </Badge>
                      ) : isReader ? (
                        <Badge size="xs" color="blue" variant="light">
                          Recalls
                        </Badge>
                      ) : (
                        <Text span c="dimmed">
                          ·
                        </Text>
                      )}
                    </Table.Td>
                  );
                })}
              </Table.Tr>
            );
          })}
        </Table.Tbody>
      </Table>
    </Table.ScrollContainer>
  );
}

function FactReadPane({
  fact,
  taskSteps,
  onSelectStep,
}: {
  fact: RecordRow;
  taskSteps: RecordRow[];
  onSelectStep: (n: number) => void;
}) {
  const writer = Number(fact.written_in_step_index);
  const readers = Array.isArray(fact.read_in_step_indices)
    ? fact.read_in_step_indices.map(Number)
    : [];
  const stepLabel = (n: number) =>
    taskSteps[n - 1]?.name ? `Step ${n} · ${String(taskSteps[n - 1].name)}` : `Step ${n}`;
  return (
    <Stack gap="lg" className="inspector-reading">
      <div>
        <Badge color="orange" variant="light" mb="xs">
          Canonical memory fact
        </Badge>
        <div className="scenario-markdown">
          <SafeMarkdown>{String(fact.fact ?? "")}</SafeMarkdown>
        </div>
      </div>
      <Group gap="xl" align="start" wrap="wrap">
        <section aria-label="Established in">
          <Text fw={600} size="sm" mb={4}>
            Established in
          </Text>
          {Number.isInteger(writer) && writer >= 1 ? (
            <Button size="xs" variant="light" color="teal" onClick={() => onSelectStep(writer)}>
              {stepLabel(writer)}
            </Button>
          ) : (
            <Text size="sm" c="dimmed">
              Not recorded
            </Text>
          )}
        </section>
        <section aria-label="Recalled in">
          <Text fw={600} size="sm" mb={4}>
            Recalled in
          </Text>
          {readers.length ? (
            <Group gap="xs" wrap="wrap">
              {readers.map((n) => (
                <Button key={n} size="xs" variant="light" color="blue" onClick={() => onSelectStep(n)}>
                  {stepLabel(n)}
                </Button>
              ))}
            </Group>
          ) : (
            <Text size="sm" c="dimmed">
              Not recalled in any step.
            </Text>
          )}
        </section>
      </Group>
      <Text size="xs" c="dimmed">
        Dependency ID: <Code>{String(fact.dependency_id ?? "not recorded")}</Code>
      </Text>
    </Stack>
  );
}

function StepStoryboardPane({
  item,
  dependencies,
  mentions,
  taskSteps,
  onSelectStep,
  onOpenJudges,
  onOpenTrace,
  hasTaskTrace,
  hasVerifierTrace,
}: {
  item: StoryboardStepItem;
  dependencies: RecordRow[];
  mentions: { stageLabel: string; criterionLabel: string; passed: boolean | null; reasoning: string }[];
  taskSteps: RecordRow[];
  onSelectStep: (n: number) => void;
  onOpenJudges: () => void;
  onOpenTrace: (component?: string) => void;
  hasTaskTrace: boolean;
  hasVerifierTrace: boolean;
}) {
  const { stepNumber: stepNum, taskStep, brief, verifierStep, unmatchedVerifier } = item;
  const workload = record(taskStep?.workload);
  const turns = Array.isArray(workload.user_turns) ? workload.user_turns : [];
  const factsById = new Map(dependencies.map((d) => [String(d.dependency_id), d]));
  const writeIds = Array.isArray(brief?.write_dependency_ids)
    ? (brief.write_dependency_ids as unknown[]).map(String)
    : [];
  const readIds = Array.isArray(brief?.read_dependency_ids)
    ? (brief.read_dependency_ids as unknown[]).map(String)
    : [];

  const checks = verifierRecords(verifierStep?.checks ?? workload.checks);
  const probes = verifierRecords(verifierStep?.memory_probes ?? workload.memory_probes);
  const oracle = record(verifierStep?.oracle);
  const calls = verifierRecords(oracle.calls);

  const toolStateCheckCount = checks.filter((c) => c.type === "tool_state").length;
  const responseCheckCount = checks.filter((c) => c.type === "agent_response_includes").length;

  const defaultExpanded: string[] = [];
  if (!taskStep && brief) defaultExpanded.push("brief");
  if (checks.length) defaultExpanded.push("checks");
  if (!taskStep && !brief) {
    if (probes.length) defaultExpanded.push("probes");
    if (calls.length > 0 || oracle.response != null) defaultExpanded.push("oracle");
  }

  return (
    <Stack gap="lg" className="inspector-reading">
      {/* Step Header */}
      <Group justify="space-between" align="start" wrap="wrap" gap="xs">
        <div>
          <Group gap="xs" mb={4}>
            <Badge color={unmatchedVerifier ? "orange" : "teal"} variant="light">
              {unmatchedVerifier ? "Unmatched verifier step" : `Step ${stepNum}`}
            </Badge>
            {item.stepIdCode != null && <Code>{item.stepIdCode}</Code>}
          </Group>
          <Title order={4}>{item.name}</Title>
        </div>
        <Group gap="xs">
          {hasTaskTrace && (
            <Button size="compact-xs" variant="subtle" onClick={() => onOpenTrace("dataset_task")}>
              Task trace
            </Button>
          )}
          {hasVerifierTrace && (
            <Button size="compact-xs" variant="subtle" onClick={() => onOpenTrace("verifier")}>
              Verifier trace
            </Button>
          )}
        </Group>
      </Group>

      {/* Inline Judge Mentions for this step */}
      {mentions.length > 0 && (
        <Stack gap="xs">
          {mentions.map((m, i) => (
            <Alert
              key={i}
              color={m.passed === false ? "red" : "teal"}
              variant="light"
              title={`${m.stageLabel} · ${m.criterionLabel}`}
            >
              <Text size="sm" style={{ whiteSpace: "pre-wrap" }}>
                {m.reasoning}
              </Text>
              <Button size="compact-xs" variant="subtle" mt={4} onClick={onOpenJudges}>
                Open full judge scorecard →
              </Button>
            </Alert>
          ))}
        </Stack>
      )}

      {/* User Instruction (Always visible) */}
      {turns.length > 0 && (
        <section aria-label="Instruction">
          <Text className="eyebrow" mb={6}>
            User instruction
          </Text>
          <Paper withBorder p="md" radius="md" bg="#fbfcfd">
            {turns.map((turn, i) => (
              <div key={i} className="scenario-markdown">
                <SafeMarkdown>{String(turn)}</SafeMarkdown>
              </div>
            ))}
          </Paper>
        </section>
      )}

      {/* Memory Flow for this step (Always visible when present) */}
      {(writeIds.length > 0 || readIds.length > 0) && (
        <section aria-label="Step memory flow">
          <Text className="eyebrow" mb={8}>
            Memory flow
          </Text>
          <Stack gap="xs">
            {readIds.map((depId) => {
              const dep = factsById.get(depId);
              const writer = Number(dep?.written_in_step_index);
              return (
                <Paper key={`read-${depId}`} withBorder p="sm" radius="md" bg="#f0f7ff" style={{ borderColor: "#b8d9ff" }}>
                  <Group justify="space-between" gap="xs" mb={4}>
                    <Badge size="xs" color="blue" variant="light">
                      Recalls from memory
                    </Badge>
                    {Number.isInteger(writer) && writer >= 1 && (
                      <Anchor
                        component="button"
                        type="button"
                        size="xs"
                        onClick={() => onSelectStep(writer)}
                      >
                        Established in Step {writer}
                        {taskSteps[writer - 1]?.name ? ` (${String(taskSteps[writer - 1].name)})` : ""}
                      </Anchor>
                    )}
                  </Group>
                  <Text size="sm">{String(dep?.fact ?? depId)}</Text>
                </Paper>
              );
            })}
            {writeIds.map((depId) => {
              const dep = factsById.get(depId);
              const readers = Array.isArray(dep?.read_in_step_indices)
                ? dep.read_in_step_indices.map(Number)
                : [];
              return (
                <Paper key={`write-${depId}`} withBorder p="sm" radius="md" bg="#effaf6" style={{ borderColor: "#9ee2d4" }}>
                  <Group justify="space-between" gap="xs" mb={4}>
                    <Badge size="xs" color="teal" variant="light">
                      Establishes in memory
                    </Badge>
                    {readers.length > 0 && (
                      <Group gap={6}>
                        <Text size="xs" c="dimmed">
                          Recalled in:
                        </Text>
                        {readers.map((r) => (
                          <Anchor
                            key={r}
                            component="button"
                            type="button"
                            size="xs"
                            onClick={() => onSelectStep(r)}
                          >
                            Step {r}
                          </Anchor>
                        ))}
                      </Group>
                    )}
                  </Group>
                  <Text size="sm">{String(dep?.fact ?? depId)}</Text>
                </Paper>
              );
            })}
          </Stack>
        </section>
      )}

      {/* Progressive Disclosure Accordions for Blueprint Brief, Checks, Probes, Oracle */}
      <Accordion key={item.id} multiple variant="separated" radius="md" defaultValue={defaultExpanded}>
        {brief && (
          <Accordion.Item value="brief">
            <Accordion.Control>
              <Group gap="xs">
                <Text fw={600} size="sm">
                  Blueprint brief &amp; key details
                </Text>
                {Array.isArray(brief.key_details) && brief.key_details.length > 0 && (
                  <Badge size="xs" variant="light" color="gray">
                    {brief.key_details.length} details
                  </Badge>
                )}
              </Group>
            </Accordion.Control>
            <Accordion.Panel>
              <Stack gap="sm">
                <div className="scenario-markdown">
                  <SafeMarkdown>{String(brief.summary ?? "No summary recorded.")}</SafeMarkdown>
                </div>
                {Array.isArray(brief.key_details) && brief.key_details.length > 0 && (
                  <ul className="blueprint-details">
                    {brief.key_details.map((detail, i) => (
                      <li key={i}>
                        <SafeMarkdown>{String(detail)}</SafeMarkdown>
                      </li>
                    ))}
                  </ul>
                )}
              </Stack>
            </Accordion.Panel>
          </Accordion.Item>
        )}

        <Accordion.Item value="checks">
          <Accordion.Control>
            <Group gap="xs">
              <Text fw={600} size="sm">
                Completion checks
              </Text>
              <Badge size="xs" variant="light" color="teal">
                {checks.length}
              </Badge>
              {toolStateCheckCount > 0 && (
                <Badge size="xs" variant="outline" color="gray">
                  {toolStateCheckCount} tool state
                </Badge>
              )}
              {responseCheckCount > 0 && (
                <Badge size="xs" variant="outline" color="gray">
                  {responseCheckCount} response
                </Badge>
              )}
            </Group>
          </Accordion.Control>
          <Accordion.Panel>
            <Stack gap="sm">
              {checks.length ? (
                checks.map((check, i) => (
                  <CompletionCheck key={String(check.check_id ?? i)} check={check} />
                ))
              ) : (
                <Text size="sm" c="dimmed">
                  No completion checks recorded for this step.
                </Text>
              )}
            </Stack>
          </Accordion.Panel>
        </Accordion.Item>

        <Accordion.Item value="probes">
          <Accordion.Control>
            <Group gap="xs">
              <Text fw={600} size="sm">
                Memory probes
              </Text>
              <Badge size="xs" variant="light" color="blue">
                {probes.length}
              </Badge>
            </Group>
          </Accordion.Control>
          <Accordion.Panel>
            <Stack gap="sm">
              {probes.length ? (
                probes.map((probe, i) => {
                  const dep = factsById.get(String(probe.probe_id));
                  return (
                    <MemoryProbe key={i} probe={probe} fallbackDescription={dep?.fact}>
                      {dep?.fact != null &&
                        probe.description != null &&
                        dep.fact !== probe.description && (
                          <div>
                            <Text size="xs" fw={600} c="dimmed">
                              Canonical blueprint fact
                            </Text>
                            <Text size="sm">{String(dep.fact)}</Text>
                          </div>
                        )}
                    </MemoryProbe>
                  );
                })
              ) : (
                <Text size="sm" c="dimmed">
                  No memory probes recorded for this step.
                </Text>
              )}
            </Stack>
          </Accordion.Panel>
        </Accordion.Item>

        {(calls.length > 0 || oracle.response != null) && (
          <Accordion.Item value="oracle">
            <Accordion.Control>
              <Group gap="xs">
                <Text fw={600} size="sm">
                  Oracle reference solution
                </Text>
                <Badge size="xs" variant="light" color="gray">
                  {calls.length} {calls.length === 1 ? "call" : "calls"}
                </Badge>
              </Group>
            </Accordion.Control>
            <Accordion.Panel>
              <Stack gap="md">
                {calls.map((call, i) => {
                  const args = oracleArguments(call);
                  const values = record(args.value);
                  return (
                    <Paper key={i} withBorder p="sm" radius="md" bg="#fbfcfd">
                      <Stack gap="xs">
                        <Group gap="xs">
                          <Badge size="xs" variant="light" color="gray">
                            Call {i + 1}
                          </Badge>
                          <Text fw={600} size="sm" ff="monospace">
                            {String(call.server ?? "unknown")}.{String(call.tool ?? "unknown")}
                          </Text>
                        </Group>
                        {args.invalid ? (
                          <Alert color="red" title="Invalid argument JSON">
                            <pre>{String(args.value)}</pre>
                          </Alert>
                        ) : !args.present ? (
                          <Text size="xs" c="dimmed">
                            Arguments were not recorded.
                          </Text>
                        ) : Object.keys(values).length ? (
                          <Table fz="xs" className="initial-state-table">
                            <Table.Thead>
                              <Table.Tr>
                                <Table.Th>Argument</Table.Th>
                                <Table.Th>Value</Table.Th>
                              </Table.Tr>
                            </Table.Thead>
                            <Table.Tbody>
                              {Object.entries(values).map(([k, v]) => (
                                <Table.Tr key={k}>
                                  <Table.Td fw={500}>{k}</Table.Td>
                                  <Table.Td>
                                    {typeof v === "object" ? (
                                      <code>{JSON.stringify(v, null, 2)}</code>
                                    ) : (
                                      String(v)
                                    )}
                                  </Table.Td>
                                </Table.Tr>
                              ))}
                            </Table.Tbody>
                          </Table>
                        ) : (
                          <Text size="xs" c="dimmed">
                            No arguments.
                          </Text>
                        )}
                      </Stack>
                    </Paper>
                  );
                })}
                {oracle.response != null && (
                  <div>
                    <Text size="xs" fw={600} c="dimmed" mb={4}>
                      Reference response
                    </Text>
                    <Paper withBorder p="sm" radius="md" bg="#fbfcfd">
                      <div className="scenario-markdown">
                        <SafeMarkdown>{String(oracle.response)}</SafeMarkdown>
                      </div>
                    </Paper>
                  </div>
                )}
              </Stack>
            </Accordion.Panel>
          </Accordion.Item>
        )}
      </Accordion>
    </Stack>
  );
}
