/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from "react";
import { Alert, Badge, Code, Group, Paper, Stack, Text, Title } from "@mantine/core";
import { qualificationSummary, record, type RecordRow } from "./generation";

export function QualificationView({
  row,
  artifact,
  hasReportArtifact,
}: {
  row: RecordRow;
  artifact: (path: string) => Promise<{ data: unknown; kind: string }>;
  hasReportArtifact: boolean;
}) {
  const qual = qualificationSummary(row);
  const [report, setReport] = useState<RecordRow | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setReport(null);
    setError("");
    if (!qual?.report || !hasReportArtifact) return;
    let cancelled = false;
    setLoading(true);
    void artifact(qual.report)
      .then((res) => {
        if (!cancelled) setReport(record(res.data));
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
  }, [qual?.report, hasReportArtifact, artifact]);

  if (!qual) {
    return (
      <Alert color="gray">
        No Harbor qualification data is recorded on this row.
      </Alert>
    );
  }

  const steps = report && Array.isArray(report.steps) ? report.steps.map(record) : [];

  return (
    <Stack gap="md">
      <Paper withBorder p="lg" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" wrap="wrap">
            <Group gap="xs">
              <Title order={4}>Harbor Qualification</Title>
              <Badge
                color={
                  qual.status === "accepted"
                    ? "teal"
                    : qual.status === "rejected"
                      ? "red"
                      : qual.status === "error"
                        ? "orange"
                        : "gray"
                }
              >
                {qual.status}
              </Badge>
              {qual.score !== null && (
                <Badge variant="light" color="gray">
                  Score: {qual.score}
                </Badge>
              )}
            </Group>
            {qual.report && <Code>{qual.report}</Code>}
          </Group>
          {qual.reason && (
            <Text size="sm" style={{ whiteSpace: "pre-wrap" }}>
              {qual.reason}
            </Text>
          )}
          {report?.error != null && (
            <Alert color="red" title="Runtime error">
              <pre>{typeof report.error === "string" ? report.error : JSON.stringify(report.error, null, 2)}</pre>
            </Alert>
          )}
        </Stack>
      </Paper>

      {loading && <Text size="sm" c="dimmed">Loading qualification evidence report…</Text>}
      {error && <Alert color="yellow">Could not load detailed report: {error}</Alert>}
      {!hasReportArtifact && qual.report && (
        <Alert color="blue">
          Open the full qualification run folder to inspect per-step Harbor replay evidence (<Code>{qual.report}</Code>).
        </Alert>
      )}

      {steps.length > 0 && (
        <Stack gap="sm">
          <Title order={5}>Step replay reports ({steps.length})</Title>
          {steps.map((step, i) => {
            const status = String(step.status ?? "unknown");
            const checks = Array.isArray(step.checks) ? step.checks.map(record) : [];
            const scores = Array.isArray(step.scores) ? step.scores.map(record) : [];
            return (
              <Paper key={i} withBorder p="md" radius="md">
                <Stack gap="xs">
                  <Group justify="space-between">
                    <Group gap="xs">
                      <Text fw={600} size="sm">
                        Step {i + 1}
                      </Text>
                      {step.step_id != null && <Code>{String(step.step_id)}</Code>}
                    </Group>
                    <Badge
                      size="sm"
                      color={
                        status === "accepted"
                          ? "teal"
                          : status === "rejected"
                            ? "red"
                            : status === "error"
                              ? "orange"
                              : "gray"
                      }
                    >
                      {status}
                    </Badge>
                  </Group>
                  {step.reason != null && <Text size="sm">{String(step.reason)}</Text>}
                  {step.error != null && (
                    <Alert color="red" variant="light">
                      <pre>
                        {typeof step.error === "string"
                          ? step.error
                          : JSON.stringify(step.error, null, 2)}
                      </pre>
                    </Alert>
                  )}
                  {checks.length > 0 && (
                    <details open={status !== "accepted"}>
                      <summary>Checks ({checks.length})</summary>
                      <pre>{JSON.stringify(checks, null, 2)}</pre>
                    </details>
                  )}
                  {scores.length > 0 && (
                    <details>
                      <summary>Scores ({scores.length})</summary>
                      <pre>{JSON.stringify(scores, null, 2)}</pre>
                    </details>
                  )}
                  {step.replay != null && (
                    <details>
                      <summary>Oracle replay output</summary>
                      <pre>{JSON.stringify(step.replay, null, 2)}</pre>
                    </details>
                  )}
                </Stack>
              </Paper>
            );
          })}
        </Stack>
      )}
    </Stack>
  );
}
