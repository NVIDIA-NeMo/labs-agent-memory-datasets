/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from "react";
import { Badge, Group, Pagination, Paper, Stack, Table, Text, Tooltip } from "@mantine/core";
import { extractRowInputs } from "./facets";
import { maxRowAttempts } from "./filters";
import {
  contentStatus,
  PIPELINE_STAGES,
  qualificationSummary,
  record,
  rowIdentifier,
  rowTitle,
} from "./generation";
import { extractJudgeSummaries } from "./judges";
import { rowHasTraces } from "./traces";
import type { RunEntry } from "./useRunEntries";

const PAGE_SIZE = 25;

export function TaskTable({
  entries,
  matchingIndices,
  onSelectRow,
}: {
  entries: RunEntry[];
  matchingIndices: number[];
  onSelectRow: (entryIndex: number) => void;
}) {
  const [page, setPage] = useState(1);
  const totalPages = Math.max(1, Math.ceil(matchingIndices.length / PAGE_SIZE));

  useEffect(() => {
    if (page > totalPages) setPage(1);
  }, [page, totalPages, matchingIndices.length]);

  const visible = matchingIndices.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  if (!matchingIndices.length) {
    return (
      <Paper withBorder p="xl" radius="md" ta="center">
        <Text fw={500}>No rows match the current filters.</Text>
        <Text size="sm" c="dimmed" mt={4}>
          Try switching the status filter to All or clearing search/facet filters.
        </Text>
      </Paper>
    );
  }

  return (
    <Stack gap="md">
      <Paper withBorder radius="md" style={{ overflow: "hidden" }}>
        <Table.ScrollContainer minWidth={880}>
          <Table aria-label="Dataset tasks" highlightOnHover verticalSpacing="sm">
            <Table.Thead bg="#f8fafb">
              <Table.Tr>
                <Table.Th w={110}>Status</Table.Th>
                <Table.Th>Task</Table.Th>
                <Table.Th w={230}>Sampled inputs</Table.Th>
                <Table.Th w={160}>Structure</Table.Th>
                <Table.Th w={165}>Pipeline &amp; judges</Table.Th>
                <Table.Th w={110}>Provenance</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {visible.map((entryIndex) => {
                const entry = entries[entryIndex];
                const { row } = entry;
                const title = rowTitle(row, entryIndex);
                const id = rowIdentifier(row, entryIndex);
                const description =
                  typeof record(row.dataset_task).description === "string"
                    ? String(record(row.dataset_task).description)
                    : typeof record(row.blueprint).description === "string"
                      ? String(record(row.blueprint).description)
                      : typeof row.scenario_description === "string"
                        ? row.scenario_description
                        : "";
                const { core, domain } = extractRowInputs(row);
                const steps = Array.isArray(record(row.dataset_task).steps)
                  ? (record(row.dataset_task).steps as unknown[]).length
                  : Array.isArray(record(row.blueprint).step_briefs)
                    ? (record(row.blueprint).step_briefs as unknown[]).length
                    : 0;
                const facts = Array.isArray(record(row.blueprint).dependencies)
                  ? (record(row.blueprint).dependencies as unknown[]).length
                  : 0;
                const checks = Array.isArray(record(row.verifier).steps)
                  ? (record(row.verifier).steps as unknown[]).reduce(
                      (sum: number, s) =>
                        sum + (Array.isArray(record(s).checks) ? (record(s).checks as unknown[]).length : 0),
                      0,
                    )
                  : 0;
                const judges = extractJudgeSummaries(entry);
                const failedJudgeCriteria = judges.flatMap((j) =>
                  j.criteria.filter((c) => c.passed === false).map((c) => c.label),
                );
                const maxAtt = maxRowAttempts(entry);
                const hasTrace = rowHasTraces(row);
                const qual = qualificationSummary(row);

                return (
                  <Table.Tr
                    key={entryIndex}
                    className="task-table-row"
                    tabIndex={0}
                    role="button"
                    aria-label={`Inspect ${title}`}
                    onClick={() => onSelectRow(entryIndex)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectRow(entryIndex);
                      }
                    }}
                  >
                    <Table.Td>
                      <Stack gap={4}>
                        <Badge
                          size="xs"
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
                              ? "× Discarded"
                              : "— Pending"}
                        </Badge>
                        {entry.outcome === "rejected" && entry.stage && (
                          <Text size="xs" c="red.7" lineClamp={1}>
                            {entry.stage}
                          </Text>
                        )}
                        {qual && (
                          <Badge
                            size="xs"
                            variant="outline"
                            color={
                              qual.status === "accepted"
                                ? "teal"
                                : qual.status === "rejected"
                                  ? "red"
                                  : "orange"
                            }
                          >
                            Qual: {qual.status}
                          </Badge>
                        )}
                      </Stack>
                    </Table.Td>
                    <Table.Td>
                      <Stack gap={2}>
                        <Group gap="xs" wrap="nowrap">
                          <Text size="xs" c="dimmed" ff="monospace">
                            #{entryIndex + 1}
                          </Text>
                          <Text size="sm" fw={600} lineClamp={1}>
                            {title}
                          </Text>
                        </Group>
                        {description && (
                          <Text size="xs" c="dimmed" lineClamp={1}>
                            {description}
                          </Text>
                        )}
                        <Group gap="xs">
                          <Text size="xs" c="dimmed" ff="monospace">
                            {id}
                          </Text>
                          {failedJudgeCriteria.length > 0 && (
                            <Text size="xs" c="red.7" lineClamp={1}>
                              Failed: {failedJudgeCriteria.slice(0, 2).join(", ")}
                              {failedJudgeCriteria.length > 2 ? ` +${failedJudgeCriteria.length - 2}` : ""}
                            </Text>
                          )}
                        </Group>
                      </Stack>
                    </Table.Td>
                    <Table.Td>
                      <Group gap={4} wrap="wrap">
                        {core
                          .filter((c) => c.key !== "n_task_steps")
                          .map((c) => (
                            <Badge key={c.key} size="xs" variant="light" color="gray">
                              {c.value.replaceAll("_", " ")}
                            </Badge>
                          ))}
                        {domain.slice(0, 1).map((d) => (
                          <Badge key={d.key} size="xs" variant="outline" color="gray">
                            {d.value.length > 22 ? `${d.value.slice(0, 20)}…` : d.value}
                          </Badge>
                        ))}
                        {!core.length && !domain.length && (
                          <Text size="xs" c="dimmed">
                            —
                          </Text>
                        )}
                      </Group>
                    </Table.Td>
                    <Table.Td>
                      <Text size="xs">
                        {steps ? `${steps} ${steps === 1 ? "step" : "steps"}` : "—"}
                        {facts ? ` · ${facts} ${facts === 1 ? "fact" : "facts"}` : ""}
                      </Text>
                      {checks > 0 && (
                        <Text size="xs" c="dimmed">
                          {checks} {checks === 1 ? "check" : "checks"}
                        </Text>
                      )}
                    </Table.Td>
                    <Table.Td>
                      <Group gap={4} wrap="nowrap">
                        {PIPELINE_STAGES.map((pill) => {
                          const hasField = row[pill.key] != null;
                          const status = hasField ? contentStatus(entry, pill.key) : "Not assessed";
                          const matchingJudge = judges.find((j) => j.component === pill.key);
                          const color =
                            status === "Rejected"
                              ? "red"
                              : status === "Accepted"
                                ? "teal"
                                : hasField
                                  ? "gray"
                                  : "gray";
                          const tooltipText = matchingJudge
                            ? `${pill.label}: ${status} (${matchingJudge.passedCount}/${matchingJudge.totalCount} judge criteria)`
                            : `${pill.label}: ${hasField ? status : "Not generated"}`;
                          return (
                            <Tooltip key={pill.key} label={tooltipText}>
                              <span
                                className={`stage-dot stage-dot-${
                                  !hasField
                                    ? "empty"
                                    : status === "Rejected"
                                      ? "rejected"
                                      : status === "Accepted"
                                        ? "accepted"
                                        : "pending"
                                }`}
                                data-color={color}
                              >
                                {pill.short}
                              </span>
                            </Tooltip>
                          );
                        })}
                      </Group>
                    </Table.Td>
                    <Table.Td>
                      <Group gap={4} wrap="wrap">
                        {maxAtt > 0 && (
                          <Badge size="xs" variant="light" color={maxAtt > 1 ? "orange" : "gray"}>
                            {maxAtt}×
                          </Badge>
                        )}
                        {hasTrace && (
                          <Badge size="xs" variant="light" color="blue">
                            Trace
                          </Badge>
                        )}
                        {!maxAtt && !hasTrace && (
                          <Text size="xs" c="dimmed">
                            —
                          </Text>
                        )}
                      </Group>
                    </Table.Td>
                  </Table.Tr>
                );
              })}
            </Table.Tbody>
          </Table>
        </Table.ScrollContainer>
      </Paper>

      {totalPages > 1 && (
        <Group justify="center">
          <Pagination
            aria-label="Task pages"
            total={totalPages}
            value={page}
            onChange={setPage}
            size="sm"
          />
        </Group>
      )}
    </Stack>
  );
}
