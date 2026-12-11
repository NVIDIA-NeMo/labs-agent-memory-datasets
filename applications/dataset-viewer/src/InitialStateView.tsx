/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useMemo, useState } from "react";
import { Badge, Group, Pagination, Paper, Stack, Table, Text, TextInput, Title } from "@mantine/core";
import { record } from "./generation";
import { initialStateTable } from "./initialState";

const PAGE_SIZE = 25;

export function InitialStateView({ state }: { state: unknown }) {
  const [query, setQuery] = useState("");
  const servers = Object.entries(record(state));
  return (
    <Stack gap="lg">
      <div>
        <Title order={4}>Initial state</Title>
        <Text size="sm" c="dimmed">
          Records available before the task starts, grouped by server and collection.
        </Text>
      </div>
      <TextInput
        label="Search initial state"
        placeholder="Search record values or map keys"
        value={query}
        onChange={(event) => setQuery(event.currentTarget.value)}
      />
      {!servers.length && <Text c="dimmed">No server state is recorded.</Text>}
      {servers.map(([server, seed]) => {
        const collections =
          seed !== null && typeof seed === "object" && !Array.isArray(seed)
            ? Object.entries(seed)
            : [["Records", seed]];
        return (
          <section key={server} aria-label={`${server} initial state`}>
            <Stack gap="md">
              <Title order={5}>{server}</Title>
              {!collections.length && <Text c="dimmed">No collections are recorded for this server.</Text>}
              {collections.map(([name, value]) => (
                <StateCollection
                  key={`${name}:${query}`}
                  server={server}
                  name={String(name)}
                  value={value}
                  query={query}
                />
              ))}
            </Stack>
          </section>
        );
      })}
    </Stack>
  );
}

function StateCollection({
  server,
  name,
  value,
  query,
}: {
  server: string;
  name: string;
  value: unknown;
  query: string;
}) {
  const table = useMemo(() => initialStateTable(value), [value]);
  const [page, setPage] = useState(1);
  const matching = table.rows.flatMap((row, index) =>
    !query ||
    `${table.keys?.[index] ?? ""} ${JSON.stringify(row)}`.toLowerCase().includes(query.toLowerCase())
      ? [index]
      : [],
  );
  const pages = Math.ceil(matching.length / PAGE_SIZE);
  const visible = matching.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group justify="space-between">
          <Title order={6}>{name.replaceAll("_", " ")}</Title>
          <Badge variant="light" color="gray">
            {query ? `${matching.length} of ${table.rows.length}` : table.rows.length} records
          </Badge>
        </Group>
        {!matching.length ? (
          <Text size="sm" c="dimmed">
            {table.rows.length ? "No records match this search." : "This collection is empty."}
          </Text>
        ) : !table.columns.length ? (
          <Text size="sm" c="dimmed">
            These records have no fields.
          </Text>
        ) : (
          <Table.ScrollContainer minWidth={Math.max(480, table.columns.length * 140)} mah={420} type="native">
            <Table
              aria-label={`${server} ${name}`}
              className="initial-state-table"
              striped
              highlightOnHover
              stickyHeader
            >
              <Table.Thead>
                <Table.Tr>
                  {table.keys && <Table.Th>Map key</Table.Th>}
                  {table.columns.map((column) => (
                    <Table.Th key={column}>{column}</Table.Th>
                  ))}
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {visible.map((index) => (
                  <Table.Tr key={index}>
                    {table.keys && <Table.Td>{table.keys[index]}</Table.Td>}
                    {table.columns.map((column) => (
                      <Table.Td key={column}>
                        <StateCell
                          value={table.rows[index][column]}
                          missing={!Object.hasOwn(table.rows[index], column)}
                        />
                      </Table.Td>
                    ))}
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        )}
        {pages > 1 && (
          <Pagination
            aria-label={`${name} record pages`}
            total={pages}
            value={page}
            onChange={setPage}
            size="sm"
          />
        )}
      </Stack>
    </Paper>
  );
}

function StateCell({ value, missing }: { value: unknown; missing: boolean }) {
  if (missing)
    return (
      <Text span c="dimmed" title="Field not present">
        —
      </Text>
    );
  if (value === null)
    return (
      <Text span c="dimmed">
        null
      </Text>
    );
  if (typeof value === "object") return <code>{JSON.stringify(value, null, 2)}</code>;
  return <>{String(value)}</>;
}
