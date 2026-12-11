/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useRef, useState } from "react";
import { Alert, Badge, Button, Group, Paper, Stack, Table, Text, Title } from "@mantine/core";
import Markdown from "react-markdown";
import { CompletionCheck, MemoryProbe } from "./VerificationDetails";
import { record, type InspectedRow, type RecordRow } from "./generation";
import { oracleArguments, verifierPlan, verifierRecords } from "./verifierPlan";
import { verifierStepIssues } from "./taskStepIssues";

export function VerifierView({ entry }: { entry: InspectedRow }) {
  const plan = verifierPlan(entry.row);
  const issues = verifierStepIssues(entry);
  const [selected, setSelected] = useState<number | null>(null);
  const details = useRef<HTMLElement>(null);
  const current =
    plan.steps.find((step) => step.key === selected) ??
    plan.steps.find((step) => issues.has(step.number ?? 0)) ??
    plan.steps[0];
  const totals = plan.steps.reduce(
    (sum, item) => ({
      checks: sum.checks + verifierRecords(item.step.checks).length,
      probes: sum.probes + verifierRecords(item.step.memory_probes).length,
      calls: sum.calls + verifierRecords(record(item.step.oracle).calls).length,
    }),
    { checks: 0, probes: 0, calls: 0 },
  );
  const checks = verifierRecords(current?.step.checks);
  const probes = verifierRecords(current?.step.memory_probes);
  const oracle = record(current?.step.oracle);
  const calls = verifierRecords(oracle.calls);
  const reasons = issues.get(current?.number ?? 0) ?? [];
  return (
    <Stack gap="lg">
      <div>
        <Title order={4}>Verification plan</Title>
        <Text size="sm" c="dimmed">
          Generated checks, memory expectations, and reference behavior for each task step.
        </Text>
      </div>
      <Group gap="xs">
        <Badge variant="light">{plan.steps.length} steps</Badge>
        <Badge variant="light">{totals.checks} checks</Badge>
        <Badge variant="light">{totals.probes} memory probes</Badge>
        <Badge variant="light">{totals.calls} oracle calls</Badge>
      </Group>
      {plan.missing.length > 0 && (
        <Alert color="yellow" title="Missing verifier entries">
          Task steps {plan.missing.join(", ")} have no verifier entry.
        </Alert>
      )}
      {plan.steps.some((step) => step.number === null) && (
        <Alert color="yellow">
          Some verifier step IDs do not match a task step. Their entries are shown below.
        </Alert>
      )}
      {!current ? (
        <Text c="dimmed">No verifier steps are recorded.</Text>
      ) : (
        <div className="verifier-layout">
          <section aria-label="Verifier step overview">
            <Table aria-label="Verifier step overview" highlightOnHover>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Step</Table.Th>
                  <Table.Th>Checks</Table.Th>
                  <Table.Th>Store</Table.Th>
                  <Table.Th>Recall</Table.Th>
                  <Table.Th>Calls</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {plan.steps.map((item) => {
                  const memory = verifierRecords(item.step.memory_probes);
                  return (
                    <Table.Tr
                      key={item.key}
                      bg={
                        issues.has(item.number ?? 0)
                          ? "red.0"
                          : item.key === current.key
                            ? "teal.0"
                            : undefined
                      }
                    >
                      <Table.Td>
                        <Button
                          variant="subtle"
                          color={issues.has(item.number ?? 0) ? "red" : "teal"}
                          className="verifier-step-button"
                          aria-pressed={item.key === current.key}
                          onClick={() => {
                            setSelected(item.key);
                            requestAnimationFrame(() => {
                              details.current?.scrollIntoView({ behavior: "smooth", block: "start" });
                              details.current?.focus({ preventScroll: true });
                            });
                          }}
                        >
                          {item.number === null ? "Unmatched" : `Step ${item.number}`} · {item.title}
                        </Button>
                      </Table.Td>
                      <Table.Td>{verifierRecords(item.step.checks).length}</Table.Td>
                      <Table.Td>{memory.filter((probe) => probe.expected_in === "write").length}</Table.Td>
                      <Table.Td>{memory.filter((probe) => probe.expected_in === "read").length}</Table.Td>
                      <Table.Td>{verifierRecords(record(item.step.oracle).calls).length}</Table.Td>
                    </Table.Tr>
                  );
                })}
              </Table.Tbody>
            </Table>
          </section>
          <section aria-label="Verifier step details" ref={details} tabIndex={-1}>
            <Stack gap="lg">
              <div>
                <Title order={5}>
                  {current.number === null ? "Unmatched task step" : `Step ${current.number}`} ·{" "}
                  {current.title}
                </Title>
                <Text size="xs" c="dimmed">
                  Step ID: {current.id || "not recorded"}
                </Text>
              </div>
              {reasons.length > 0 && (
                <Alert color="red" title="Rejection explanation">
                  {reasons.map((reason, i) => (
                    <Text key={i} size="sm">
                      {reason}
                    </Text>
                  ))}
                </Alert>
              )}
              {Array.isArray(record(current.task.workload).user_turns) && (
                <section aria-label="Verifier task context">
                  <Title order={6}>User instruction</Title>
                  {(record(current.task.workload).user_turns as unknown[]).map((turn, i) => (
                    <div key={i} className="scenario-markdown">
                      <Markdown>{String(turn)}</Markdown>
                    </div>
                  ))}
                </section>
              )}
              <section aria-label="Completion checks">
                <Stack gap="sm">
                  <Title order={6}>Completion checks</Title>
                  {!checks.length && <Text c="dimmed">No completion checks are recorded for this step.</Text>}
                  {checks.map((check, i) => (
                    <CompletionCheck key={String(check.check_id ?? i)} check={check} />
                  ))}
                </Stack>
              </section>
              <section aria-label="Memory probes">
                <Stack gap="sm">
                  <Title order={6}>Memory probes</Title>
                  {!probes.length && <Text c="dimmed">No memory probes are recorded for this step.</Text>}
                  {probes.map((probe, i) => {
                    const dependency = verifierRecords(record(entry.row.blueprint).dependencies).find(
                      (fact) => fact.dependency_id === probe.probe_id,
                    );
                    return (
                      <MemoryProbe key={i} probe={probe} fallbackDescription={dependency?.fact}>
                        {dependency?.fact != null &&
                          probe.description != null &&
                          dependency.fact !== probe.description && (
                            <div>
                              <Text size="sm" fw={600}>
                                Canonical blueprint fact
                              </Text>
                              <div className="scenario-markdown">
                                <Markdown>{String(dependency.fact)}</Markdown>
                              </div>
                            </div>
                          )}
                      </MemoryProbe>
                    );
                  })}
                </Stack>
              </section>
              <section aria-label="Oracle tool calls">
                <Stack gap="sm">
                  <Title order={6}>Oracle tool calls</Title>
                  <Text size="sm" c="dimmed">
                    Reference calls in execution order.
                  </Text>
                  {!calls.length && <Text c="dimmed">No oracle calls are recorded for this step.</Text>}
                  {calls.map((call, i) => (
                    <OracleCall key={i} call={call} number={i + 1} />
                  ))}
                </Stack>
              </section>
              <section aria-label="Oracle reference response">
                <Title order={6}>Reference response</Title>
                {oracle.response != null ? (
                  <div className="scenario-markdown">
                    <Markdown>{String(oracle.response)}</Markdown>
                  </div>
                ) : (
                  <Text c="dimmed">No reference response is recorded.</Text>
                )}
              </section>
            </Stack>
          </section>
        </div>
      )}
    </Stack>
  );
}

function OracleCall({ call, number }: { call: RecordRow; number: number }) {
  const args = oracleArguments(call);
  const values = record(args.value);
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group>
          <Badge variant="light" color="gray">
            Call {number}
          </Badge>
          <Text fw={600} style={{ overflowWrap: "anywhere" }}>
            {String(call.server ?? "Unknown server")}.{String(call.tool ?? "Unknown tool")}
          </Text>
        </Group>
        {args.invalid ? (
          <Alert color="red" title="Invalid argument JSON">
            <pre>{String(args.value)}</pre>
          </Alert>
        ) : !args.present ? (
          <Text size="sm" c="dimmed">
            Arguments were not recorded.
          </Text>
        ) : Object.keys(values).length ? (
          <Table aria-label={`Call ${number} arguments`} className="initial-state-table">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Argument</Table.Th>
                <Table.Th>Value</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {Object.entries(values).map(([key, value]) => (
                <Table.Tr key={key}>
                  <Table.Td>{key}</Table.Td>
                  <Table.Td>
                    {typeof value === "object" ? (
                      <code>{JSON.stringify(value, null, 2)}</code>
                    ) : (
                      String(value)
                    )}
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        ) : args.value !== null && typeof args.value === "object" && !Array.isArray(args.value) ? (
          <Text size="sm" c="dimmed">
            No arguments.
          </Text>
        ) : (
          <pre>{JSON.stringify(args.value, null, 2)}</pre>
        )}
      </Stack>
    </Paper>
  );
}
