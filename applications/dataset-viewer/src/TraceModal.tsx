/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from "react";
import { Alert, Badge, Button, Code, Group, Modal, Paper, Stack, Tabs, Text } from "@mantine/core";
import { record, type RecordRow } from "./generation";
import { componentTraces, traceMessages, traceText, type ComponentTrace } from "./traces";
import { attemptCount } from "./attempts";

export function TraceButton({ row, component, label }: { row: RecordRow; component: string; label: string }) {
  const [opened, setOpened] = useState(false);
  const traces = componentTraces(row, component);
  if (!traces.length) return null;
  return (
    <Group justify="flex-end" mb="sm">
      <Button
        variant="light"
        size="xs"
        aria-label={`${label} traces (${traces.length})`}
        onClick={() => setOpened(true)}
      >
        View traces ({traces.length})
      </Button>
      <Modal
        opened={opened}
        onClose={() => setOpened(false)}
        title={`${label} traces`}
        size="min(1100px, calc(100vw - 32px))"
      >
        {opened &&
          (traces.length === 1 ? (
            <TraceConversation trace={traces[0]} row={row} />
          ) : (
            <Tabs defaultValue={traces[0].column} keepMounted={false}>
              <Tabs.List aria-label={`${label} trace columns`}>
                {traces.map((trace) => (
                  <Tabs.Tab key={trace.column} value={trace.column}>
                    {trace.label}
                  </Tabs.Tab>
                ))}
              </Tabs.List>
              {traces.map((trace) => (
                <Tabs.Panel key={trace.column} value={trace.column} pt="md">
                  <TraceConversation trace={trace} row={row} />
                </Tabs.Panel>
              ))}
            </Tabs>
          ))}
      </Modal>
    </Group>
  );
}

function TraceConversation({ trace, row }: { trace: ComponentTrace; row: RecordRow }) {
  const messages = traceMessages(trace.value);
  const column = trace.column.split("__")[0];
  const attempts = attemptCount(row[`${column}__attempts`]);
  return (
    <Stack gap="md">
      <div>
        <Text size="xs" c="dimmed">
          Source column
        </Text>
        <Code className="trace-column">{trace.column}</Code>
      </div>
      <Text size="sm">
        Column attempts ({column}): {attempts ?? "unavailable"}
      </Text>
      {messages === null ? (
        <Alert color="yellow">
          This trace is not a message list. Open Raw trace to inspect its original value.
        </Alert>
      ) : !messages.length ? (
        <Text c="dimmed">No messages were recorded in this trace.</Text>
      ) : (
        <>
          <Text size="sm" c="dimmed">
            {messages.length} messages in recorded order
          </Text>
          <Stack component="ol" className="trace-messages" gap="md" aria-label="Trace messages">
            {messages.map((message, i) => (
              <TraceMessage key={i} value={message} number={i + 1} />
            ))}
          </Stack>
        </>
      )}
      <details>
        <summary>Raw trace</summary>
        <pre>{traceText(trace.value)}</pre>
      </details>
    </Stack>
  );
}

function TraceMessage({ value, number }: { value: unknown; number: number }) {
  const message = record(value);
  const role = String(message.role ?? "Unknown role");
  const parts = Array.isArray(message.content)
    ? message.content
    : message.content == null
      ? []
      : [message.content];
  const calls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
  return (
    <Paper component="li" withBorder radius="md" p="md" aria-label={`Message ${number}: ${role}`}>
      <details open={role !== "system" && role !== "user"}>
        <summary>
          <Badge variant="light" color={role === "assistant" ? "teal" : role === "tool" ? "orange" : "gray"}>
            {role}
          </Badge>
          <Text component="span" size="xs" c="dimmed" ml="sm">
            Message {number}
            {role === "system" || role === "user" ? " · expand to inspect prompt" : ""}
          </Text>
        </summary>
        <Stack gap="sm" mt="sm">
          {message.tool_call_id != null && (
            <Text size="xs">
              Tool call ID: <Code>{String(message.tool_call_id)}</Code>
            </Text>
          )}
          {message.reasoning_content != null && (
            <details>
              <summary>Reasoning</summary>
              <pre>{traceText(message.reasoning_content)}</pre>
            </details>
          )}
          {parts.map((part, i) =>
            typeof part === "string" ||
            (record(part).type === "text" && typeof record(part).text === "string") ? (
              <div key={i} className="trace-message-content">
                {typeof part === "string" ? part : String(record(part).text)}
              </div>
            ) : (
              <pre key={i}>{traceText(part)}</pre>
            ),
          )}
          {calls.map((call, i) => {
            const item = record(call);
            const fn = record(item.function);
            return (
              <div key={i}>
                <Text size="sm" fw={600}>
                  Tool call: {String(fn.name ?? item.name ?? "Unknown tool")}
                </Text>
                {item.id != null && (
                  <Text size="xs">
                    Tool call ID: <Code>{String(item.id)}</Code>
                  </Text>
                )}
                <pre>{traceText(fn.arguments ?? item.arguments ?? call)}</pre>
              </div>
            );
          })}
          {!Object.keys(message).length && <pre>{traceText(value)}</pre>}
          <details>
            <summary>Raw message</summary>
            <pre>{traceText(value)}</pre>
          </details>
        </Stack>
      </details>
    </Paper>
  );
}
