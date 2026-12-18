/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import { Alert, Button, Divider, Group, Text } from "@mantine/core";
import { demo } from "./demo";
import { OverviewView } from "./OverviewView";
import { FilterBar } from "./FilterBar";
import { TaskTable } from "./TaskTable";
import { TaskDetailView } from "./TaskDetailView";
import { summarizeFacets } from "./facets";
import { createDefaultFilters, filterAndSortRows, type RowFilters } from "./filters";
import { useRunEntries } from "./useRunEntries";
import { NativeDatasetPicker } from "./NativeDatasetPicker";
import { importRunFolder } from "./runFolder";
import { importDataset, records, type Generation, type Inspection } from "./generation";

const localServer = import.meta.env.DEV;

async function api(route: string, body?: unknown) {
  const res = await fetch(
    `${import.meta.env.BASE_URL}api/${route}`,
    body === undefined
      ? {}
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  );
  const data = await res.json();
  if (!res.ok || data.error) throw Error(data.error ?? "Request failed.");
  return data;
}

type PrimaryView = "overview" | "tasks";

export function App() {
  const [inspection, setInspection] = useState<Inspection>(() => ({
    generation: { label: "Atlas · example dataset", artifacts: [], metadata: {}, warnings: [] },
    data: demo(),
  }));
  const [view, setView] = useState<PrimaryView>("tasks");
  const [activeEntryIndex, setActiveEntryIndex] = useState<number | null>(0);
  const [inspectionVersion, setInspectionVersion] = useState(0);
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const [busy, setBusy] = useState(false);

  const artifactLoader = useCallback(
    (file: string) =>
      inspection.artifact
        ? inspection.artifact(file)
        : api("artifact", { id: inspection.generation.id, path: file }),
    [inspection],
  );
  const runEntries = useRunEntries(inspection, artifactLoader);

  const [filters, setFilters] = useState<RowFilters>(() => createDefaultFilters(runEntries.entries));
  const facets = useMemo(() => summarizeFacets(runEntries.entries), [runEntries.entries]);
  const matchingIndices = useMemo(
    () => filterAndSortRows(runEntries.entries, filters),
    [runEntries.entries, filters],
  );

  // Reconcile default filters whenever entries load for a newly opened dataset/run.
  useEffect(() => {
    setFilters((current) => {
      const nextDefault = createDefaultFilters(runEntries.entries);
      const hasCustomFilters =
        Boolean(current.query) ||
        current.stage !== "all" ||
        current.criterion !== "all" ||
        current.retries !== "all" ||
        current.hasTraces !== "all" ||
        current.qualification !== "all" ||
        Object.keys(current.facets).length > 0;
      if (hasCustomFilters) return current;
      return nextDefault;
    });
  }, [runEntries.entries]);

  const activeEntry =
    activeEntryIndex !== null ? runEntries.entries[activeEntryIndex] ?? null : null;

  const openEntry = useCallback((entryIdx: number) => {
    setActiveEntryIndex(entryIdx);
    setView("tasks");
  }, []);

  const exploreTasks = useCallback(
    (patch?: Partial<RowFilters>) => {
      setFilters({
        ...createDefaultFilters(runEntries.entries),
        ...patch,
        facets: patch?.facets ?? {},
      });
      setActiveEntryIndex(null);
      setView("tasks");
    },
    [runEntries.entries],
  );

  const load = useCallback(
    (
      data: unknown,
      name: string,
      generation?: Generation,
      customArtifact?: Inspection["artifact"],
    ) => {
      const list = records(data);
      const nextGeneration = generation ?? { label: name, artifacts: [], metadata: {}, warnings: [] };
      setInspection({ generation: nextGeneration, data, artifact: customArtifact });
      setInspectionVersion((v) => v + 1);
      setFilters(createDefaultFilters([]));

      const hasRunMetrics = Object.keys(nextGeneration.metadata).length > 0;
      if (hasRunMetrics) {
        setView("overview");
        setActiveEntryIndex(null);
      } else if (list.length === 1) {
        setView("tasks");
        setActiveEntryIndex(0);
      } else {
        setView("tasks");
        setActiveEntryIndex(null);
      }
    },
    [],
  );

  useEffect(() => {
    if (!localServer) return;
    void api("dataset")
      .then((d) => {
        if (!d.mounted) return;
        load(d.data, d.label, d.generation);
      })
      .catch((e) => setMessage({ text: String(e), error: true }));
  }, [load]);

  async function importFile(file: File | null) {
    if (!file) return;
    setBusy(true);
    try {
      const data = await importDataset(file);
      load(data, file.name);
      setMessage(null);
    } catch (error) {
      setMessage({ text: `Cannot open dataset: ${error}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  async function importFolder(files: File[]) {
    setBusy(true);
    try {
      const source = await importRunFolder(files);
      load(source.data, source.generation.label, source.generation, source.artifact);
      setMessage(null);
    } catch (error) {
      setMessage({ text: `Cannot open run folder: ${error}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  const activePosition =
    activeEntryIndex !== null ? matchingIndices.indexOf(activeEntryIndex) : -1;
  const navList = activePosition >= 0 ? matchingIndices : runEntries.entries.map((_, i) => i);
  const navPos =
    activePosition >= 0
      ? activePosition
      : activeEntryIndex !== null
        ? navList.indexOf(activeEntryIndex)
        : 0;
  const stepTo = (delta: number) => {
    if (!navList.length) return;
    const nextPos = (navPos + delta + navList.length) % navList.length;
    openEntry(navList[nextPos]);
  };

  return (
    <div className="app">
      <header className="topbar">
        <Group gap="sm" wrap="nowrap" style={{ minWidth: 0 }}>
          <div className="mark">◈</div>
          <div>
            <Text fw={700} size="sm">
              MEMORY
            </Text>
            <Text size="xs" c="dimmed">
              Dataset viewer
            </Text>
          </div>
          <Divider orientation="vertical" mx="xs" />
          <Group gap={4} role="navigation" aria-label="Primary sections" wrap="nowrap">
            <Button
              size="xs"
              variant={view === "overview" ? "light" : "subtle"}
              onClick={() => setView("overview")}
            >
              Overview
            </Button>
            <Button
              size="xs"
              variant={view === "tasks" ? "light" : "subtle"}
              onClick={() => {
                setView("tasks");
                setActiveEntryIndex(null);
              }}
            >
              Tasks ({runEntries.entries.length})
            </Button>
          </Group>
          <Divider orientation="vertical" mx="xs" />
          <div role="region" aria-label="Dataset file" style={{ minWidth: 0 }}>
            <Text size="sm" fw={500} style={{ overflowWrap: "anywhere" }} lineClamp={1}>
              {inspection.generation.label}
            </Text>
            <Text size="xs" c="dimmed">
              {runEntries.entries.length} {runEntries.entries.length === 1 ? "row" : "rows"}
            </Text>
          </div>
        </Group>

        <Group gap="xs" wrap="nowrap">
          <NativeDatasetPicker
            disabled={busy}
            onFile={(file) => void importFile(file)}
            onFolder={(files) => void importFolder(files)}
            onError={(error) => setMessage({ text: `Cannot open dataset: ${error}`, error: true })}
          />
        </Group>
      </header>

      {message && (
        <Alert
          color={message.error ? "red" : "teal"}
          withCloseButton
          onClose={() => setMessage(null)}
          style={{ borderRadius: 0 }}
        >
          <Text size="sm" style={{ whiteSpace: "pre-line" }}>
            {message.text}
          </Text>
        </Alert>
      )}

      {view === "overview" ? (
        <OverviewView
          generation={inspection.generation}
          entries={runEntries.entries}
          loading={runEntries.loading}
          error={runEntries.error}
          selectedArtifact={runEntries.selectedArtifact}
          onSelectArtifact={(path) => runEntries.setSelectedArtifact(path)}
          rawData={runEntries.rawData}
          rawKind={runEntries.rawKind}
          onExploreTasks={exploreTasks}
        />
      ) : activeEntry !== null && activeEntryIndex !== null ? (
        <TaskDetailView
          key={`${inspectionVersion}:${activeEntryIndex}`}
          entry={activeEntry}
          entryIndex={activeEntryIndex}
          filteredPosition={Math.max(0, navPos)}
          filteredTotal={navList.length}
          generation={inspection.generation}
          artifact={artifactLoader}
          onBack={() => setActiveEntryIndex(null)}
          onPrev={() => stepTo(-1)}
          onNext={() => stepTo(1)}
        />
      ) : (
        <main className="tasks-view" aria-label="Task explorer">
          <div className="tasks-container">
            {runEntries.error && (
              <Alert color="red" mb="md">
                {runEntries.error}
              </Alert>
            )}
            <FilterBar
              entries={runEntries.entries}
              facets={facets}
              filters={filters}
              onChange={setFilters}
              matchCount={matchingIndices.length}
            />
            {runEntries.loading && (
              <Text size="sm" c="dimmed" mt="xs">
                Loading run artifacts…
              </Text>
            )}
            <div style={{ marginTop: 14 }}>
              <TaskTable
                entries={runEntries.entries}
                matchingIndices={matchingIndices}
                onSelectRow={openEntry}
              />
            </div>
          </div>
        </main>
      )}
    </div>
  );
}
