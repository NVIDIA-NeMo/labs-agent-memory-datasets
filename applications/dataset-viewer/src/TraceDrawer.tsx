/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useState } from "react";
import {
  Alert,
  Badge,
  Button,
  CloseButton,
  Code,
  CopyButton,
  Group,
  Paper,
  Stack,
  Tabs,
  Text,
} from "@mantine/core";
import { attemptCount } from "./attempts";
import { record, type RecordRow } from "./generation";
import {
  allRowTraces,
  groupTraceAttempts,
  prettyJsonText,
  rowReasoningContents,
  traceMessages,
  traceText,
  type ComponentTrace,
  type TraceAttemptMessage,
} from "./traces";

export function TraceDrawer({
  row,
  opened,
  onClose,
  initialComponent,
  initialColumn,
}: {
  row: RecordRow;
  opened: boolean;
  onClose: () => void;
  initialComponent?: string;
  initialColumn?: string;
}) {
  const [wide, setWide] = useState(false);
  const groups = useMemo(() => allRowTraces(row), [row]);
  const reasoningEntries = useMemo(() => rowReasoningContents(row), [row]);

  const tabs = useMemo(() => {
    const items: { value: string; label: string; count: number }[] = groups.map((g) => ({
      value: g.component,
      label: g.label,
      count: g.traces.length,
    }));
    if (reasoningEntries.length) {
      items.push({ value: "__reasoning__", label: "Extracted reasoning", count: reasoningEntries.length });
    }
    return items;
  }, [groups, reasoningEntries]);

  const [activeGroup, setActiveGroup] = useState<string | null>(null);
  const [activeTraceCol, setActiveTraceCol] = useState<string | null>(null);

  useEffect(() => {
    if (!opened) return;
    if (initialColumn) {
      for (const group of groups) {
        if (group.traces.some((t) => t.column === initialColumn)) {
          setActiveGroup(group.component);
          setActiveTraceCol(initialColumn);
          return;
        }
      }
    }
    if (initialComponent && tabs.some((t) => t.value === initialComponent)) {
      setActiveGroup(initialComponent);
      const group = groups.find((g) => g.component === initialComponent);
      setActiveTraceCol(group?.traces[0]?.column ?? null);
      return;
    }
    const first = tabs[0]?.value ?? null;
    setActiveGroup(first);
    const firstGroup = groups.find((g) => g.component === first);
    setActiveTraceCol(firstGroup?.traces[0]?.column ?? null);
  }, [opened, initialComponent, initialColumn, groups, tabs]);

  useEffect(() => {
    if (!opened) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [opened, onClose]);

  if (!opened) return null;

  const currentGroup = groups.find((g) => g.component === activeGroup) ?? groups[0];

  return (
    <aside
      className="trace-drawer-panel"
      role="complementary"
      aria-label="Generation traces and reasoning"
      style={{ width: wide ? "min(1140px, 95vw)" : "min(680px, 95vw)" }}
    >
      <div className="trace-drawer-header">
        <Group gap="sm">
          <Text fw={700} size="sm">
            Generation traces &amp; reasoning
          </Text>
          <Button
            size="compact-xs"
            variant="default"
            onClick={() => setWide((w) => !w)}
          >
            {wide ? "Side-by-side width" : "Expand width"}
          </Button>
        </Group>
        <CloseButton aria-label="Close traces" onClick={onClose} />
      </div>

      <div className="trace-drawer-body">
        {!tabs.length ? (
          <Alert color="gray">
            No traces or extracted reasoning columns are stored on this row. Generate datasets with{" "}
            <Code>--trace</Code> to retain conversation traces.
          </Alert>
        ) : (
          <Stack gap="md">
            <Tabs
              value={activeGroup ?? tabs[0].value}
              onChange={(val) => {
                setActiveGroup(val);
                const group = groups.find((g) => g.component === val);
                setActiveTraceCol(group?.traces[0]?.column ?? null);
              }}
            >
              <Tabs.List aria-label="Trace stage groups">
                {tabs.map((tab) => (
                  <Tabs.Tab key={tab.value} value={tab.value}>
                    {tab.label} ({tab.count})
                  </Tabs.Tab>
                ))}
              </Tabs.List>
            </Tabs>

            {activeGroup === "__reasoning__" ? (
              <Stack gap="md">
                {reasoningEntries.map((entry) => (
                  <Paper key={entry.column} withBorder p="md" radius="md">
                    <Stack gap="xs">
                      <Group justify="space-between">
                        <Text fw={600} size="sm">
                          {entry.label}
                        </Text>
                        <Code>{entry.column}</Code>
                      </Group>
                      <pre className="trace-pre">{entry.text}</pre>
                    </Stack>
                  </Paper>
                ))}
              </Stack>
            ) : currentGroup ? (
              currentGroup.traces.length === 1 ? (
                <TraceConversationView trace={currentGroup.traces[0]} row={row} />
              ) : (
                <Tabs
                  value={
                    currentGroup.traces.some((t) => t.column === activeTraceCol)
                      ? activeTraceCol
                      : currentGroup.traces[0].column
                  }
                  onChange={setActiveTraceCol}
                  keepMounted={false}
                >
                  <Tabs.List aria-label={`${currentGroup.label} trace columns`}>
                    {currentGroup.traces.map((trace) => (
                      <Tabs.Tab key={trace.column} value={trace.column}>
                        {trace.label}
                      </Tabs.Tab>
                    ))}
                  </Tabs.List>
                  {currentGroup.traces.map((trace) => (
                    <Tabs.Panel key={trace.column} value={trace.column} pt="md">
                      <TraceConversationView trace={trace} row={row} />
                    </Tabs.Panel>
                  ))}
                </Tabs>
              )
            ) : null}
          </Stack>
        )}
      </div>
    </aside>
  );
}

function TraceConversationView({ trace, row }: { trace: ComponentTrace; row: RecordRow }) {
  const messages = traceMessages(trace.value);
  const grouped = useMemo(() => (messages ? groupTraceAttempts(messages) : null), [messages]);
  const column = trace.column.split("__")[0];
  const attempts = attemptCount(row[`${column}__attempts`]);
  const maxAttempt = grouped?.reduce((m, item) => Math.max(m, item.attempt), 1) ?? 1;

  return (
    <Stack gap="md">
      <Group justify="space-between" wrap="wrap" gap="xs">
        <Group gap="xs">
          <Code className="trace-column">{trace.column}</Code>
          <Badge variant="light" color={attempts !== null && attempts > 1 ? "orange" : "gray"}>
            {attempts !== null ? `${attempts} ${attempts === 1 ? "attempt" : "attempts"}` : "Attempts unavailable"}
          </Badge>
          {grouped && maxAttempt > 1 && (
            <Badge variant="light" color="yellow">
              {maxAttempt} turns in trace
            </Badge>
          )}
        </Group>
        <CopyButton value={traceText(trace.value)}>
          {({ copied, copy }) => (
            <Button size="compact-xs" variant="default" onClick={copy}>
              {copied ? "Copied trace" : "Copy raw trace"}
            </Button>
          )}
        </CopyButton>
      </Group>

      {grouped === null ? (
        <Alert color="yellow">
          This trace is not a message list. Expand Raw trace below to inspect its original value.
        </Alert>
      ) : !grouped.length ? (
        <Text c="dimmed" size="sm">
          No messages were recorded in this trace.
        </Text>
      ) : (
        <Stack component="ol" className="trace-messages" gap="sm" aria-label="Trace messages">
          {grouped.map((item, idx) => {
            const prev = idx > 0 ? grouped[idx - 1] : null;
            const showAttemptDivider = maxAttempt > 1 && (!prev || prev.attempt !== item.attempt);
            return (
              <div key={item.index}>
                {showAttemptDivider && (
                  <Group gap="xs" my="xs">
                    <Badge
                      size="xs"
                      variant="filled"
                      color={item.attempt === 1 ? "teal" : "orange"}
                    >
                      Attempt {item.attempt}
                      {item.attempt > 1 ? " · Revision" : ""}
                    </Badge>
                  </Group>
                )}
                <TraceMessageCard item={item} />
              </div>
            );
          })}
        </Stack>
      )}

      <details>
        <summary>Raw trace</summary>
        <pre className="trace-pre">{traceText(trace.value)}</pre>
      </details>
    </Stack>
  );
}

function TraceMessageCard({ item }: { item: TraceAttemptMessage }) {
  const message = record(item.value);
  const role = String(message.role ?? "Unknown role");
  const parts = Array.isArray(message.content)
    ? message.content
    : message.content == null
      ? []
      : [message.content];
  const calls = Array.isArray(message.tool_calls) ? message.tool_calls : [];

  const isCollapsedByDefault = item.kind === "system" || item.kind === "initial_prompt";
  const isCorrection = item.kind === "correction";
  const badgeColor =
    isCorrection
      ? "orange"
      : role === "assistant"
        ? "teal"
        : role === "tool"
          ? "blue"
          : "gray";

  return (
    <Paper
      component="li"
      withBorder
      radius="md"
      p="md"
      className={isCorrection ? "trace-card trace-card-correction" : "trace-card"}
      aria-label={`Message ${item.index + 1}: ${role}`}
    >
      <details open={!isCollapsedByDefault}>
        <summary>
          <Badge variant="light" color={badgeColor}>
            {isCorrection ? "Correction feedback" : role}
          </Badge>
          <Text component="span" size="xs" c="dimmed" ml="sm">
            Message {item.index + 1}
            {item.kind === "system"
              ? " · system prompt (click to expand)"
              : item.kind === "initial_prompt"
                ? " · initial prompt (click to expand)"
                : ""}
          </Text>
        </summary>
        <Stack gap="sm" mt="sm">
          {message.tool_call_id != null && (
            <Text size="xs">
              Tool call ID: <Code>{String(message.tool_call_id)}</Code>
            </Text>
          )}
          {message.reasoning_content != null && (
            <details open={role === "assistant" && !parts.length}>
              <summary>Model reasoning</summary>
              <pre className="trace-pre">{traceText(message.reasoning_content)}</pre>
            </details>
          )}
          {parts.map((part, i) => {
            if (
              typeof part === "string" ||
              (record(part).type === "text" && typeof record(part).text === "string")
            ) {
              const rawText = typeof part === "string" ? part : String(record(part).text);
              const { formatted, isJson } = prettyJsonText(rawText);
              return (
                <div key={i}>
                  {isJson ? (
                    <Stack gap={4}>
                      <Group justify="space-between">
                        <Badge size="xs" variant="outline" color="gray">
                          Structured JSON
                        </Badge>
                        <CopyButton value={formatted}>
                          {({ copied, copy }) => (
                            <Button size="compact-xs" variant="subtle" onClick={copy}>
                              {copied ? "Copied" : "Copy JSON"}
                            </Button>
                          )}
                        </CopyButton>
                      </Group>
                      <pre className="trace-pre">{formatted}</pre>
                    </Stack>
                  ) : (
                    <div className="trace-message-content">{rawText}</div>
                  )}
                </div>
              );
            }
            return (
              <pre key={i} className="trace-pre">
                {traceText(part)}
              </pre>
            );
          })}
          {calls.map((call, i) => {
            const itemCall = record(call);
            const fn = record(itemCall.function);
            const rawArgs = fn.arguments ?? itemCall.arguments ?? call;
            const argsText =
              typeof rawArgs === "string" ? prettyJsonText(rawArgs).formatted : traceText(rawArgs);
            return (
              <Paper key={i} withBorder p="sm" radius="sm" bg="#f8fafb">
                <Text size="sm" fw={600}>
                  Tool call: {String(fn.name ?? itemCall.name ?? "Unknown tool")}
                </Text>
                {itemCall.id != null && (
                  <Text size="xs" c="dimmed">
                    ID: <Code>{String(itemCall.id)}</Code>
                  </Text>
                )}
                <pre className="trace-pre">{argsText}</pre>
              </Paper>
            );
          })}
          {!Object.keys(message).length && <pre className="trace-pre">{traceText(item.value)}</pre>}
          <details>
            <summary>Raw message</summary>
            <pre className="trace-pre">{traceText(item.value)}</pre>
          </details>
        </Stack>
      </details>
    </Paper>
  );
}
