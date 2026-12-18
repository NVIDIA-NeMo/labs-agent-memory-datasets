/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import { inspectRows, outcomeSources, type Inspection, type InspectedRow } from "./generation";

export type RunEntry = InspectedRow;

export interface RunEntriesState {
  entries: RunEntry[];
  loading: boolean;
  error: string;
  selectedArtifact: string;
  setSelectedArtifact: (path: string) => void;
  rawData: unknown;
  rawKind: string;
}

export interface RunLoadResult {
  entries: RunEntry[];
  rawData: unknown;
  rawKind: string;
  error: string;
}

/**
 * Load combined run entries (published dataset rows plus any discovered rejection artifacts).
 * Per-artifact failures are isolated so initial rows and other artifacts still render.
 */
export async function loadCombinedRunEntries(
  inspection: Inspection,
  artifact: (path: string) => Promise<{ data: unknown; kind: string }>,
): Promise<RunLoadResult> {
  const initial: RunEntry[] = inspectRows(inspection.data);
  const sources = inspection.generation.id
    ? outcomeSources(inspection.generation, initial.length > 0)
    : [];
  if (!sources.length) {
    return { entries: initial, rawData: inspection.data, rawKind: "rows", error: "" };
  }

  const settled = await Promise.allSettled(
    sources.map(async (source) => {
      const result = await artifact(source);
      return inspectRows(result.data, source);
    }),
  );

  const batches: RunEntry[] = [];
  const errors: string[] = [];
  settled.forEach((result, idx) => {
    if (result.status === "fulfilled") {
      batches.push(...result.value);
    } else {
      errors.push(`${sources[idx]}: ${String(result.reason)}`);
    }
  });

  return {
    entries: [...initial, ...batches],
    rawData: inspection.data,
    rawKind: "rows",
    error: errors.length
      ? `Failed to load ${errors.length} artifact${errors.length === 1 ? "" : "s"}: ${errors.join("; ")}`
      : "",
  };
}

/**
 * Load and cache combined run outcomes (published dataset + stage rejections) once per opened
 * inspection, so switching between Overview, Tasks, and Task Detail never re-fetches Parquet files.
 */
export function useRunEntries(
  inspection: Inspection,
  artifact: (path: string) => Promise<{ data: unknown; kind: string }>,
): RunEntriesState {
  const [artifactSelection, setArtifactSelection] = useState<{ inspection: Inspection; path: string }>({
    inspection,
    path: "",
  });
  const selectedArtifact = artifactSelection.inspection === inspection ? artifactSelection.path : "";
  const setSelectedArtifact = useCallback(
    (path: string) => setArtifactSelection({ inspection, path }),
    [inspection],
  );

  const initialEntries = useMemo(() => inspectRows(inspection.data), [inspection]);
  const [loaded, setLoaded] = useState<{
    inspection: Inspection;
    artifact: string;
    entries: RunEntry[];
    rawData: unknown;
    rawKind: string;
    error: string;
  } | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;

    if (selectedArtifact) {
      setLoading(true);
      void artifact(selectedArtifact)
        .then((result) => {
          if (cancelled) return;
          const rows: RunEntry[] =
            result.kind === "rows" ? inspectRows(result.data, selectedArtifact) : [];
          setLoaded({
            inspection,
            artifact: selectedArtifact,
            entries: rows,
            rawData: result.data,
            rawKind: result.kind,
            error: "",
          });
        })
        .catch((e) => {
          if (cancelled) return;
          setLoaded({
            inspection,
            artifact: selectedArtifact,
            entries: [],
            rawData: null,
            rawKind: "rows",
            error: String(e),
          });
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
      return () => {
        cancelled = true;
      };
    }

    const sources = inspection.generation.id
      ? outcomeSources(inspection.generation, initialEntries.length > 0)
      : [];
    if (!sources.length) {
      setLoaded({
        inspection,
        artifact: "",
        entries: initialEntries,
        rawData: inspection.data,
        rawKind: "rows",
        error: "",
      });
      setLoading(false);
      return;
    }

    setLoading(true);
    void loadCombinedRunEntries(inspection, artifact)
      .then((result) => {
        if (cancelled) return;
        setLoaded({
          inspection,
          artifact: "",
          entries: result.entries,
          rawData: result.rawData,
          rawKind: result.rawKind,
          error: result.error,
        });
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [inspection, selectedArtifact, initialEntries, artifact]);

  const isCurrent = loaded !== null && loaded.inspection === inspection && loaded.artifact === selectedArtifact;

  return {
    entries: isCurrent ? loaded.entries : selectedArtifact ? [] : initialEntries,
    loading,
    error: isCurrent ? loaded.error : "",
    selectedArtifact,
    setSelectedArtifact,
    rawData: isCurrent ? loaded.rawData : selectedArtifact ? null : inspection.data,
    rawKind: isCurrent ? loaded.rawKind : "rows",
  };
}
