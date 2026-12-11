/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useId, useRef } from "react";
import { Alert, Badge, Button, Group, Paper, Stack, Text, Title } from "@mantine/core";
import Markdown from "react-markdown";
import { record, type InspectedRow } from "./generation";
import { taskStepIssues } from "./taskStepIssues";

export function TaskDescription({ entry }: { entry: InspectedRow }) {
  const task = record(entry.row.dataset_task);
  const steps = Array.isArray(task.steps) ? task.steps.map(record) : [];
  const issues = taskStepIssues(entry);
  const stepRefs = useRef(new Map<number, HTMLElement>());
  const headingId = useId();
  return (
    <Stack gap="lg">
      <div>
        <Title order={4}>{String(task.title ?? "Generated task")}</Title>
        {typeof task.description === "string" && (
          <div className="scenario-markdown">
            <Markdown>{task.description}</Markdown>
          </div>
        )}
        <Text size="xs" c="dimmed">
          Task ID: {String(task.task_id ?? "unavailable")} · {steps.length} steps
        </Text>
      </div>
      {issues.size > 0 && (
        <Alert color="red" title="Steps referenced in the rejection">
          <Stack gap="sm">
            <Text size="sm">
              The judge names these steps in its explanation. Review the highlighted instructions below.
            </Text>
            <Group gap="xs">
              {[...issues.keys()]
                .sort((a, b) => a - b)
                .map((number) => (
                  <Button
                    key={number}
                    color="red"
                    variant="light"
                    size="xs"
                    onClick={() => {
                      const step = stepRefs.current.get(number);
                      step?.scrollIntoView({ behavior: "smooth", block: "center" });
                      step?.focus({ preventScroll: true });
                    }}
                  >
                    Jump to step {number}
                  </Button>
                ))}
            </Group>
          </Stack>
        </Alert>
      )}
      {!steps.length && <Text c="dimmed">No steps are available in this task.</Text>}
      {steps.map((step, index) => {
        const number = index + 1;
        const reasons = issues.get(number) ?? [];
        const workload = record(step.workload);
        const turns = Array.isArray(workload.user_turns) ? workload.user_turns : [];
        return (
          <Paper
            key={String(step.step_id ?? index)}
            component="article"
            withBorder
            p="lg"
            radius="md"
            tabIndex={-1}
            aria-labelledby={`${headingId}-${number}`}
            className={reasons.length ? "task-step task-step-rejected" : "task-step"}
            ref={(element) => {
              if (element) stepRefs.current.set(number, element);
              else stepRefs.current.delete(number);
            }}
          >
            <Stack gap="sm">
              <Group justify="space-between" align="start">
                <Title order={5} id={`${headingId}-${number}`}>
                  Step {number} · {String(step.name ?? "Untitled step")}
                </Title>
                {reasons.length > 0 && <Badge color="red">Referenced in rejection</Badge>}
              </Group>
              <Text size="sm" fw={600}>
                User instruction
              </Text>
              {turns.length ? (
                turns.map((turn, i) => (
                  <div className="scenario-markdown" key={i}>
                    <Markdown>{String(turn)}</Markdown>
                  </div>
                ))
              ) : (
                <Text c="dimmed">No user instruction is available.</Text>
              )}
              {reasons.length > 0 && (
                <Alert color="red" title="Rejection explanation">
                  {reasons.map((reason, i) => (
                    <Text key={i} size="sm">
                      {reason}
                    </Text>
                  ))}
                </Alert>
              )}
            </Stack>
          </Paper>
        );
      })}
    </Stack>
  );
}
