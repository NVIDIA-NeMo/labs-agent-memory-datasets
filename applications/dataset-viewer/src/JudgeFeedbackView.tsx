/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Alert, Badge, Button, Group, Paper, Stack, Text, Title } from "@mantine/core";
import type { InspectedRow } from "./generation";
import { extractJudgeSummaries } from "./judges";
import { componentTraces } from "./traces";

export function JudgeFeedbackView({
  entry,
  onJumpToStep,
  onOpenTrace,
}: {
  entry: InspectedRow;
  onJumpToStep?: (stepNumber: number) => void;
  onOpenTrace?: (component?: string, column?: string) => void;
}) {
  const summaries = extractJudgeSummaries(entry);

  if (!summaries.length) {
    return (
      <Alert color="gray" title="No judge evaluations recorded">
        This row does not contain semantic quality judge columns or rejection criteria (for example,
        hand-authored or example tasks).
      </Alert>
    );
  }

  return (
    <Stack gap="lg">
      <Group gap="xs" wrap="wrap">
        {summaries.map((summary) => (
          <Badge
            key={summary.stageKey}
            size="md"
            variant="light"
            color={
              summary.status === "failed"
                ? "red"
                : summary.status === "passed"
                  ? "teal"
                  : "gray"
            }
          >
            {summary.label}: {summary.passedCount}/{summary.totalCount} passed
          </Badge>
        ))}
      </Group>

      {summaries.map((summary) => {
        const compTraces = summary.component ? componentTraces(entry.row, summary.component) : [];
        const judgeTraceCol = `${summary.column}__trace`;
        const judgeTrace =
          compTraces.find((t) => t.column === judgeTraceCol) ??
          (entry.row[judgeTraceCol] != null ? { column: judgeTraceCol } : undefined);
        const genTraceCol = summary.producingColumn ? `${summary.producingColumn}__trace` : null;
        const genTrace = genTraceCol
          ? compTraces.find((t) => t.column === genTraceCol) ??
            (entry.row[genTraceCol] != null ? { column: genTraceCol } : undefined)
          : undefined;

        return (
          <Paper
            key={summary.stageKey}
            withBorder
            p="lg"
            radius="md"
            className={summary.status === "failed" ? "judge-card judge-card-failed" : "judge-card"}
          >
            <Stack gap="md">
              <Group justify="space-between" align="start" wrap="wrap">
                <div>
                  <Group gap="xs">
                    <Title order={4}>{summary.label}</Title>
                    <Badge
                      variant="light"
                      color={
                        summary.status === "failed"
                          ? "red"
                          : summary.status === "passed"
                            ? "teal"
                            : "gray"
                      }
                    >
                      {summary.status === "failed"
                        ? `Failed (${summary.failedCount} of ${summary.totalCount})`
                        : summary.status === "passed"
                          ? `Passed (${summary.passedCount}/${summary.totalCount})`
                          : "Evaluated"}
                    </Badge>
                    {summary.attempts !== null && (
                      <Badge variant="light" color={summary.attempts > 1 ? "orange" : "gray"}>
                        {summary.attempts === 1
                          ? "Passed on 1st attempt"
                          : `${summary.attempts} generation attempts`}
                      </Badge>
                    )}
                  </Group>
                  <Text size="xs" c="dimmed" mt={4}>
                    Source column: {summary.column}
                  </Text>
                </div>

                <Group gap="xs">
                  {genTrace && onOpenTrace && (
                    <Button
                      size="xs"
                      variant="default"
                      onClick={() => onOpenTrace(summary.component ?? undefined, genTrace.column)}
                    >
                      View generation trace
                    </Button>
                  )}
                  {judgeTrace && onOpenTrace && (
                    <Button
                      size="xs"
                      variant="light"
                      onClick={() => onOpenTrace(summary.component ?? undefined, judgeTrace.column)}
                    >
                      View judge trace
                    </Button>
                  )}
                </Group>
              </Group>

              {summary.attempts !== null && summary.attempts > 1 && genTrace && onOpenTrace && (
                <Alert color="orange" variant="light">
                  <Group justify="space-between" wrap="wrap" gap="xs">
                    <Text size="sm">
                      This stage required <strong>{summary.attempts} attempts</strong> (earlier validation or judge
                      feedback triggered revisions).
                    </Text>
                    <Button
                      size="compact-xs"
                      variant="light"
                      color="orange"
                      onClick={() => onOpenTrace(summary.component ?? undefined, genTrace.column)}
                    >
                      Inspect revision turns in trace →
                    </Button>
                  </Group>
                </Alert>
              )}

              <Stack gap="sm">
                {summary.criteria.map((criterion) => (
                  <Paper
                    key={criterion.key}
                    withBorder
                    p="md"
                    radius="md"
                    bg={criterion.passed === false ? "#fff5f5" : "#fbfcfd"}
                    style={{
                      borderColor: criterion.passed === false ? "#ffa8a8" : "#e5e9ed",
                    }}
                  >
                    <Stack gap="xs">
                      <Group justify="space-between" wrap="wrap" gap="xs">
                        <Group gap="xs">
                          <Badge
                            size="sm"
                            variant={criterion.passed === false ? "filled" : "light"}
                            color={
                              criterion.passed === false
                                ? "red"
                                : criterion.passed === true
                                  ? "teal"
                                  : "gray"
                            }
                          >
                            {criterion.passed === false
                              ? "× Fail"
                              : criterion.passed === true
                                ? "✓ Pass"
                                : "—"}
                          </Badge>
                          <Text fw={600} size="sm">
                            {criterion.label}
                          </Text>
                        </Group>
                        <Text size="xs" c="dimmed" ff="monospace">
                          Score: {criterion.score ?? "—"}
                          {criterion.minScore !== null ? ` (required ≥ ${criterion.minScore})` : ""}
                        </Text>
                      </Group>

                      {criterion.error && (
                        <Alert color="red" variant="light">
                          {criterion.error}
                        </Alert>
                      )}

                      {criterion.reasoning ? (
                        <Text size="sm" style={{ whiteSpace: "pre-wrap", lineHeight: 1.6 }}>
                          {criterion.reasoning}
                        </Text>
                      ) : (
                        <Text size="xs" c="dimmed">
                          No detailed reasoning text recorded for this criterion.
                        </Text>
                      )}

                      {criterion.referencedSteps.length > 0 && onJumpToStep && (
                        <Group gap={6} mt={2}>
                          <Text size="xs" c="dimmed">
                            Referenced steps:
                          </Text>
                          {criterion.referencedSteps.map((stepNum) => (
                            <Button
                              key={stepNum}
                              size="compact-xs"
                              variant="light"
                              color={criterion.passed === false ? "red" : "teal"}
                              onClick={() => onJumpToStep(stepNum)}
                            >
                              Jump to Step {stepNum}
                            </Button>
                          ))}
                        </Group>
                      )}
                    </Stack>
                  </Paper>
                ))}
              </Stack>
            </Stack>
          </Paper>
        );
      })}
    </Stack>
  );
}
