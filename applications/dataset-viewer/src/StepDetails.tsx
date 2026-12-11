/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Badge, Code, Divider, Stack, Text, Title } from "@mantine/core";
import Markdown from "react-markdown";
import type { Row } from "./model";
import { CompletionCheck, MemoryProbe } from "./VerificationDetails";
import { oracleArguments } from "./verifierPlan";

export function StepDetails({ row, id }: { row: Row; id: string }) {
  const index = row.dataset_task.steps.findIndex((step) => step.step_id === id);
  const step = row.dataset_task.steps[index];
  const verifier = row.verifier?.steps.find((item) => item.step_id === id) ?? step.workload;
  const oracle = row.verifier?.steps.find((item) => item.step_id === id)?.oracle;
  return (
    <Stack gap="lg" className="inspector-reading">
      <div>
        <Badge mb="sm">Step {index + 1}</Badge>
        <Title order={4}>{step.name}</Title>
      </div>
      <section aria-label="Instruction">
        <Text fw={600} size="sm">Instruction</Text>
        <Markdown>{step.workload.user_turns[0]}</Markdown>
      </section>
      <section aria-label="Completion checks">
        <Divider label="Completion checks" mb="md" />
        <Stack gap="md">
          {(verifier.checks ?? []).map((check) => (
            <CompletionCheck key={check.check_id} check={check} />
          ))}
          {!verifier.checks?.length && <Text size="sm" c="dimmed">No completion checks are recorded for this step.</Text>}
        </Stack>
      </section>
      <section aria-label="Memory probes">
        <Divider label="Memory probes" mb="md" />
        <Stack gap="sm">
          {(verifier.memory_probes ?? []).map((probe) => (
            <MemoryProbe key={probe.probe_id} probe={probe} />
          ))}
          {!verifier.memory_probes?.length && <Text size="sm" c="dimmed">No memory probes are recorded for this step.</Text>}
        </Stack>
      </section>
      {oracle && (
        <section aria-label="Reference solution">
          <Divider label="Reference solution" mb="md" />
          <Stack gap="sm">
            {oracle.calls.map((call, index) => {
              const argumentsResult = oracleArguments(call);
              return <details key={index}>
                <summary>{index + 1}. {call.server}.{call.tool}</summary>
                <Code block>{argumentsResult.invalid ? `Invalid arguments JSON: ${String(argumentsResult.value)}` : JSON.stringify(argumentsResult.value, null, 2)}</Code>
              </details>;
            })}
            {typeof oracle.response === "string" && <Markdown>{oracle.response}</Markdown>}
          </Stack>
        </section>
      )}
      <Text size="xs" c="dimmed">Step ID: <Code>{id}</Code></Text>
    </Stack>
  );
}
