/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from "react";
import {
  Badge,
  Button,
  Group,
  Paper,
  SegmentedControl,
  Select,
  Stack,
  Text,
  TextInput,
} from "@mantine/core";
import type { FacetSummary } from "./facets";
import {
  activeFilterCount,
  availableCriterionOptions,
  availableQualificationStatuses,
  availableStages,
  createDefaultFilters,
  defaultOutcomeFilter,
  type OutcomeFilter,
  type QualificationFilter,
  type RetryFilter,
  type RowFilters,
  type SortDirection,
  type SortField,
  type TraceFilter,
} from "./filters";
import type { RunEntry } from "./useRunEntries";

export function FilterBar({
  entries,
  facets,
  filters,
  onChange,
  matchCount,
}: {
  entries: RunEntry[];
  facets: FacetSummary[];
  filters: RowFilters;
  onChange: (next: RowFilters) => void;
  matchCount: number;
}) {
  const [showAllFacets, setShowAllFacets] = useState(false);
  const acceptedCount = entries.filter((e) => e.outcome === "successful").length;
  const rejectedCount = entries.filter((e) => e.outcome === "rejected").length;
  const pendingCount = entries.filter((e) => e.outcome === "pending").length;
  const defaultOutcome = defaultOutcomeFilter(entries);
  const stages = availableStages(entries);
  const criterionOptions = availableCriterionOptions(entries);
  const activeCriterionLabel =
    criterionOptions.find((option) => option.value === filters.criterion)?.label ??
    filters.criterion.replaceAll("_", " ");
  const qualificationStatuses = availableQualificationStatuses(entries);
  const activeCount = activeFilterCount(filters, defaultOutcome);
  const visibleFacets = showAllFacets ? facets : facets.slice(0, 4);
  const hiddenFacetCount = Math.max(0, facets.length - 4);

  const outcomeOptions: { value: OutcomeFilter; label: string }[] = [
    ...(acceptedCount > 0 ? [{ value: "successful" as const, label: `Accepted (${acceptedCount})` }] : []),
    ...(rejectedCount > 0 ? [{ value: "rejected" as const, label: `Discarded (${rejectedCount})` }] : []),
    ...(pendingCount > 0 ? [{ value: "pending" as const, label: `Pending (${pendingCount})` }] : []),
    { value: "all", label: `All (${entries.length})` },
  ];

  const update = (patch: Partial<RowFilters>) => onChange({ ...filters, ...patch });

  return (
    <Paper withBorder p="md" radius="md" className="filter-bar">
      <Stack gap="sm">
        <Group justify="space-between" align="end" wrap="wrap" gap="sm">
          <Group align="end" wrap="wrap" gap="sm" style={{ flex: 1 }}>
            <TextInput
              aria-label="Search tasks"
              placeholder="Search titles, instructions, facts, or input IDs…"
              value={filters.query}
              onChange={(e) => update({ query: e.currentTarget.value })}
              style={{ flex: "1 1 260px", maxWidth: 420 }}
              size="sm"
            />
            <SegmentedControl
              aria-label="Row status"
              size="xs"
              value={filters.outcome}
              onChange={(v) => {
                const outcome = v as OutcomeFilter;
                update(outcome === "successful" ? { outcome, stage: "all" } : { outcome });
              }}
              data={outcomeOptions}
            />
          </Group>

          <Group gap="xs" wrap="nowrap">
            <Select
              aria-label="Sort by"
              size="xs"
              w={140}
              value={filters.sortBy}
              onChange={(v) => update({ sortBy: (v ?? "index") as SortField })}
              data={[
                { value: "index", label: "Sort: Row order" },
                { value: "title", label: "Sort: Title" },
                { value: "steps", label: "Sort: Steps" },
                { value: "facts", label: "Sort: Facts" },
                { value: "attempts", label: "Sort: Attempts" },
                { value: "status", label: "Sort: Status" },
              ]}
            />
            <Button
              size="xs"
              variant="default"
              aria-label="Toggle sort direction"
              onClick={() => update({ sortDir: (filters.sortDir === "asc" ? "desc" : "asc") as SortDirection })}
            >
              {filters.sortDir === "asc" ? "↑" : "↓"}
            </Button>
          </Group>
        </Group>

        <Group gap="xs" wrap="wrap" align="end">
          {stages.length > 0 && (
            <Select
              aria-label="Rejection stage"
              placeholder="Rejection stage"
              size="xs"
              w={185}
              value={filters.stage}
              onChange={(v) => update({ stage: v ?? "all" })}
              data={[
                { value: "all", label: "Stage: All" },
                ...stages.map((s) => ({ value: s, label: s })),
              ]}
            />
          )}

          {criterionOptions.length > 0 && (
            <>
              <Select
                aria-label="Judge criterion"
                placeholder="Judge criterion"
                searchable
                size="xs"
                w={240}
                value={filters.criterion}
                onChange={(v) => update({ criterion: v ?? "all" })}
                data={[
                  { value: "all", label: "Criterion: All" },
                  ...criterionOptions.map((c) => ({ value: c.value, label: c.label })),
                ]}
              />
              {filters.criterion !== "all" && (
                <Select
                  aria-label="Criterion outcome"
                  size="xs"
                  w={115}
                  value={filters.criterionStatus}
                  onChange={(v) =>
                    update({ criterionStatus: (v ?? "failed") as "failed" | "passed" | "any" })
                  }
                  data={[
                    { value: "failed", label: "Failed" },
                    { value: "passed", label: "Passed" },
                    { value: "any", label: "Any score" },
                  ]}
                />
              )}
            </>
          )}

          <Select
            aria-label="Retries"
            size="xs"
            w={145}
            value={filters.retries}
            onChange={(v) => update({ retries: (v ?? "all") as RetryFilter })}
            data={[
              { value: "all", label: "Retries: All" },
              { value: "retried", label: "Retried (>1×)" },
              { value: "first_try", label: "First-try only" },
            ]}
          />

          <Select
            aria-label="Traces"
            size="xs"
            w={140}
            value={filters.hasTraces}
            onChange={(v) => update({ hasTraces: (v ?? "all") as TraceFilter })}
            data={[
              { value: "all", label: "Traces: All" },
              { value: "yes", label: "Has traces" },
              { value: "no", label: "No traces" },
            ]}
          />

          {qualificationStatuses.length > 0 && (
            <Select
              aria-label="Qualification"
              size="xs"
              w={155}
              value={filters.qualification}
              onChange={(v) => update({ qualification: (v ?? "all") as QualificationFilter })}
              data={[
                { value: "all", label: "Qualification: All" },
                ...qualificationStatuses.map((status) => ({
                  value: status,
                  label: `Qual: ${status.replaceAll("_", " ")}`,
                })),
              ]}
            />
          )}

          {visibleFacets.map((facet) => (
            <Select
              key={facet.key}
              aria-label={facet.label}
              size="xs"
              w={175}
              value={filters.facets[facet.key] ?? "all"}
              onChange={(v) =>
                update({
                  facets: {
                    ...filters.facets,
                    [facet.key]: v ?? "all",
                  },
                })
              }
              data={[
                { value: "all", label: `${facet.label}: All` },
                ...facet.buckets.map((b) => ({
                  value: b.value,
                  label: `${b.value} (${b.total})`,
                })),
              ]}
            />
          ))}

          {hiddenFacetCount > 0 && (
            <Button
              size="xs"
              variant="subtle"
              onClick={() => setShowAllFacets((v) => !v)}
            >
              {showAllFacets ? "Fewer filters" : `+ ${hiddenFacetCount} more filters`}
            </Button>
          )}
        </Group>

        <Group justify="space-between" align="center" wrap="wrap" gap="xs">
          <Group gap="xs" wrap="wrap">
            <Text size="xs" c="dimmed">
              Showing <strong>{matchCount}</strong> of {entries.length} rows
            </Text>
            {filters.outcome === "successful" && rejectedCount > 0 && (
              <Button
                size="compact-xs"
                variant="subtle"
                color="gray"
                onClick={() => update({ outcome: "all" })}
              >
                {rejectedCount} discarded hidden · Show all
              </Button>
            )}
            {filters.stage !== "all" && (
              <Badge
                size="sm"
                variant="light"
                color="red"
                style={{ cursor: "pointer" }}
                onClick={() => update({ stage: "all" })}
              >
                Stage: {filters.stage} ×
              </Badge>
            )}
            {filters.criterion !== "all" && (
              <Badge
                size="sm"
                variant="light"
                color={filters.criterionStatus === "failed" ? "red" : "teal"}
                style={{ cursor: "pointer" }}
                onClick={() => update({ criterion: "all" })}
              >
                {activeCriterionLabel} ({filters.criterionStatus}) ×
              </Badge>
            )}
            {Object.entries(filters.facets)
              .filter(([, v]) => v && v !== "all")
              .map(([k, v]) => (
                <Badge
                  key={k}
                  size="sm"
                  variant="light"
                  color="blue"
                  style={{ cursor: "pointer" }}
                  onClick={() => update({ facets: { ...filters.facets, [k]: "all" } })}
                >
                  {k.replaceAll("_", " ")}: {v} ×
                </Badge>
              ))}
          </Group>
          {activeCount > 0 && (
            <Button
              size="compact-xs"
              variant="subtle"
              onClick={() => onChange(createDefaultFilters(entries))}
            >
              Reset filters ({activeCount})
            </Button>
          )}
        </Group>
      </Stack>
    </Paper>
  );
}
