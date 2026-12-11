/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useId, useRef } from "react";
import { Alert, Badge, Button, Group, Paper, Stack, Text, Title } from "@mantine/core";
import Markdown from "react-markdown";
import { record, type InspectedRow } from "./generation";
import { blueprintStepIssues } from "./taskStepIssues";

const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

export function BlueprintDescription({ entry }: { entry: InspectedRow }) {
  const blueprint = record(entry.row.blueprint);
  const briefs = list(blueprint.step_briefs).map(record);
  const dependencies = list(blueprint.dependencies).map(record);
  const facts = new Map(
    dependencies.map((dependency) => [String(dependency.dependency_id), dependency.fact]),
  );
  const issues = blueprintStepIssues(entry);
  const headingId = useId();
  const stepRefs = useRef(new Map<number, HTMLElement>());
  function jump(number: number) {
    const step = stepRefs.current.get(number);
    step?.scrollIntoView({ behavior: "smooth", block: "center" });
    step?.focus({ preventScroll: true });
  }
  function dependencyFacts(ids: unknown) {
    return (
      <Stack gap="xs">
        {list(ids).map((id, i) => (
          <div className="scenario-markdown" key={i}>
            <Markdown>{String(facts.get(String(id)) ?? `Unresolved dependency: ${String(id)}`)}</Markdown>
          </div>
        ))}
      </Stack>
    );
  }
  return (
    <Stack gap="lg">
      <div>
        <Title order={4}>{String(blueprint.title ?? "Generated blueprint")}</Title>
        {typeof blueprint.description === "string" && (
          <div className="scenario-markdown">
            <Markdown>{blueprint.description}</Markdown>
          </div>
        )}
        <Group gap="xs">
          <Text size="sm" c="dimmed">
            {briefs.length} steps · {dependencies.length} memory dependencies
          </Text>
          {list(blueprint.stressors).map((stressor, i) => (
            <Badge key={i} variant="light" color="gray">
              {String(stressor).replaceAll("_", " ")}
            </Badge>
          ))}
        </Group>
      </div>
      {issues.size > 0 && (
        <Alert color="red" title="Blueprint steps referenced in the rejection">
          <Group gap="xs">
            {[...issues.keys()]
              .sort((a, b) => a - b)
              .map((number) => (
                <Button key={number} color="red" variant="light" size="xs" onClick={() => jump(number)}>
                  Jump to blueprint step {number}
                </Button>
              ))}
          </Group>
        </Alert>
      )}
      <div className="blueprint-layout">
        <section aria-label="Blueprint steps">
          <Stack gap="md">
            <Title order={5}>Step briefs</Title>
            {!briefs.length && <Text c="dimmed">No step briefs are available in this blueprint.</Text>}
            {briefs.map((brief, index) => {
              const number = index + 1;
              const reasons = issues.get(number) ?? [];
              return (
                <Paper
                  key={index}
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
                    <Group justify="space-between">
                      <Title order={6} id={`${headingId}-${number}`}>
                        Blueprint step {number}
                      </Title>
                      {reasons.length > 0 && <Badge color="red">Referenced in rejection</Badge>}
                    </Group>
                    <div className="scenario-markdown">
                      <Markdown>{String(brief.summary ?? "No summary available.")}</Markdown>
                    </div>
                    {list(brief.key_details).length > 0 && (
                      <div>
                        <Text size="sm" fw={600}>
                          Key details
                        </Text>
                        <ul className="blueprint-details">
                          {list(brief.key_details).map((detail, i) => (
                            <li key={i}>
                              <Markdown>{String(detail)}</Markdown>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {list(brief.write_dependency_ids).length > 0 && (
                      <div>
                        <Text size="sm" fw={600} c="teal">
                          Establishes in memory
                        </Text>
                        {dependencyFacts(brief.write_dependency_ids)}
                      </div>
                    )}
                    {list(brief.read_dependency_ids).length > 0 && (
                      <div>
                        <Text size="sm" fw={600} c="blue">
                          Recalls from memory
                        </Text>
                        {dependencyFacts(brief.read_dependency_ids)}
                      </div>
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
        </section>
        <section aria-label="Blueprint memory dependencies">
          <Stack gap="md">
            <Title order={5}>Memory dependencies</Title>
            <Text size="sm" c="dimmed">
              Facts established in one step and needed again later. Select a step to see its brief.
            </Text>
            {!dependencies.length && <Text c="dimmed">No memory dependencies are recorded.</Text>}
            {dependencies.map((dependency, index) => (
              <Paper key={index} withBorder p="md" radius="md">
                <Stack gap="sm">
                  <div className="scenario-markdown">
                    <Markdown>{String(dependency.fact ?? "No fact available.")}</Markdown>
                  </div>
                  <Group gap="xs">
                    {Number.isInteger(dependency.written_in_step_index) &&
                      Number(dependency.written_in_step_index) >= 1 &&
                      Number(dependency.written_in_step_index) <= briefs.length && (
                        <Button
                          variant="light"
                          color="teal"
                          size="xs"
                          onClick={() => jump(Number(dependency.written_in_step_index))}
                        >
                          Established at step {String(dependency.written_in_step_index)}
                        </Button>
                      )}
                    {list(dependency.read_in_step_indices).map((step, i) =>
                      Number.isInteger(step) && Number(step) >= 1 && Number(step) <= briefs.length ? (
                        <Button key={i} variant="light" size="xs" onClick={() => jump(Number(step))}>
                          Recalled at step {String(step)}
                        </Button>
                      ) : null,
                    )}
                  </Group>
                  <Text size="xs" c="dimmed">
                    {String(dependency.dependency_id ?? "")}
                  </Text>
                </Stack>
              </Paper>
            ))}
          </Stack>
        </section>
      </div>
    </Stack>
  );
}
