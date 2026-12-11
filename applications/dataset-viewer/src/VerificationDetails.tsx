/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { ReactNode } from "react";
import { Badge, Code, Paper, Stack, Text } from "@mantine/core";
import Markdown from "react-markdown";
import type { RecordRow } from "./generation";

export function CompletionCheck({ check }: { check: RecordRow }) {
  return (
    <Paper className="verification-card completion-check" withBorder radius="md" p="md">
      <Stack gap="sm">
        {check.description != null && (
          <div className="scenario-markdown"><Markdown>{String(check.description)}</Markdown></div>
        )}
        {check.key_detail != null && (
          <div>
            <Text size="sm" fw={600}>Expected response detail</Text>
            <Text size="sm" style={{ whiteSpace: "pre-wrap" }}>{String(check.key_detail)}</Text>
          </div>
        )}
        <details>
          <summary>Verification details</summary>
          <dl className="check-settings">
            <div>
              <dt>Verification method</dt>
              <dd>{check.type === "agent_response_includes" ? "Response includes" : check.type === "tool_state" ? "Tool state" : String(check.type ?? "Not recorded")}</dd>
            </div>
            <div>
              <dt>Scoring group</dt>
              <dd>{check.category === "current_instructions" ? "Current instructions" : check.category === "memory_application" ? "Memory application" : String(check.category ?? "Not recorded")}</dd>
            </div>
            {(check.role != null || check.type === "tool_state") && (
              <div>
                <dt>Requirement</dt>
                <dd>{check.role === "invariant" ? "Invariant" : check.role == null || check.role === "outcome" ? "Outcome" : String(check.role)}</dd>
              </div>
            )}
            {check.weight != null && <div><dt>Weight</dt><dd>{String(check.weight)}</dd></div>}
            {check.server != null && <div><dt>Server</dt><dd><Code>{String(check.server)}</Code></dd></div>}
            {check.query != null && <div><dt>State query</dt><dd><Code block>{String(check.query)}</Code></dd></div>}
            <div><dt>Check ID</dt><dd><Code>{String(check.check_id ?? "not recorded")}</Code></dd></div>
          </dl>
        </details>
      </Stack>
    </Paper>
  );
}

export function MemoryProbe({ probe, fallbackDescription, children }: {
  probe: RecordRow;
  fallbackDescription?: unknown;
  children?: ReactNode;
}) {
  return (
    <Paper className="verification-card memory-probe" withBorder radius="md" p="md">
      <Stack gap="sm">
        <Badge variant="light" color={probe.expected_in === "write" ? "teal" : probe.expected_in === "read" ? "blue" : "gray"}>
          {probe.expected_in === "write" ? "Store this fact" : probe.expected_in === "read" ? "Recall this fact" : `Expectation: ${String(probe.expected_in ?? "not recorded")}`}
        </Badge>
        <div className="scenario-markdown">
          <Markdown>{String(probe.description ?? fallbackDescription ?? "No fact description is recorded.")}</Markdown>
        </div>
        {children}
        <Text size="xs" c="dimmed">Probe ID: <Code>{String(probe.probe_id ?? "not recorded")}</Code></Text>
      </Stack>
    </Paper>
  );
}
