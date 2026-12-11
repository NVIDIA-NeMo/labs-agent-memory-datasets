/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Alert,
  Badge,
  Button,
  Divider,
  Group,
  JsonInput,
  Modal,
  MultiSelect,
  Select,
  Stack,
  Tabs,
  Text,
  Textarea,
  TextInput,
  Title,
} from "@mantine/core";
import { Graph, type Selection } from "./Graph";
import { StepInspector, FactInspector, EnvironmentInspector } from "./Inspectors";
import {
  addStep,
  changedRows,
  connect,
  decode,
  draftSchema,
  problems,
  removeStep,
  reorder,
  type CatalogServer,
  type Draft,
  type Row,
} from "./model";
import { demo } from "./demo";
import { GenerationView } from "./GenerationView";
import { NativeDatasetPicker, pickNativeFile, type NativeFileHandle } from "./NativeDatasetPicker";
import { importRunFolder } from "./runFolder";
import { saveNativeFile, type NativeSource } from "./nativeFile";
import { finalDataset, importDataset, records, type Generation, type Inspection } from "./generation";
import { readDraft, reconcileDraft, writeDraft, type CachedDraft } from "./draftCache";

const localServer = import.meta.env.DEV;
const recovered = readDraft();
const CATALOG_DEBOUNCE_MS = 400;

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

const emptyDraft: Draft = { name: "", instruction: "", summary: "", key_details: [], checks: [] };
export function App() {
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [view, setView] = useState("dataset");
  const [finalAvailable, setFinalAvailable] = useState(true);
  const [readOnlySource, setReadOnlySource] = useState(recovered?.readOnlySource ?? false);
  const [history, setHistory] = useState<{ past: Row[][]; rows: Row[]; future: Row[][] }>({
    past: [],
    rows: recovered?.rows ?? demo(),
    future: [],
  });
  const { rows } = history;
  const [original, setOriginal] = useState<unknown>(recovered?.original ?? rows);
  const [baseline, setBaseline] = useState(recovered?.baseline ?? JSON.stringify(rows));
  const [label, setLabel] = useState(recovered?.label ?? "Atlas · example dataset");
  const [mounted, setMounted] = useState(recovered?.mounted ?? false);
  const [revision, setRevision] = useState(recovered?.revision ?? "");
  const [sourcePath, setSourcePath] = useState(recovered?.sourcePath ?? "");
  const nativeSource = useRef<NativeSource | null>(null);
  const [nativeLinked, setNativeLinked] = useState(false);
  const [taskIndex, setTaskIndex] = useState(recovered?.taskIndex ?? 0);
  const [selected, setSelected] = useState<Selection | null>(
    recovered?.selected ?? { kind: "step", id: "step-1" },
  );
  const [tab, setTab] = useState<string | null>("graph");
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorEditing, setInspectorEditing] = useState(false);
  const [catalog, setCatalog] = useState<CatalogServer[]>([]);
  const [activeServers, setActiveServers] = useState<string[]>([]);
  const [environmentErrors, setEnvironmentErrors] = useState<string[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(localServer);
  const [domain, setDomain] = useState("");
  const [llm, setLlm] = useState(false);
  const [llmLoading, setLlmLoading] = useState(true);
  const [llmError, setLlmError] = useState("");
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const [abandonOpen, setAbandonOpen] = useState(false);
  const [pendingChecks, setPendingChecks] = useState(false);
  const [pendingState, setPendingState] = useState(false);
  const [viewVersion, setViewVersion] = useState(0);
  const [deleteId, setDeleteId] = useState<string | null>(null);
  const [link, setLink] = useState<{ source: string; target: string; fact: string; text: string } | null>(
    null,
  );
  const [adding, setAdding] = useState(false);
  const [after, setAfter] = useState("1");
  const [reads, setReads] = useState<string[]>([]);
  const [draft, setDraft] = useState<Draft>(emptyDraft);
  const [checksText, setChecksText] = useState("[]");
  const [dialogError, setDialogError] = useState("");
  const grouped = useRef({ key: "", time: 0 });
  const catalogDelay = useRef(0);
  const pendingDraft = useRef<CachedDraft | null>(null);
  const draftWarned = useRef(false);
  const row = rows[taskIndex];
  const environmentKey = JSON.stringify({
    tool_state: row.tool_state,
    environment: row.dataset_task.environment,
  });
  const dirty = useMemo(() => baseline !== JSON.stringify(rows), [baseline, rows]);
  const changed = useMemo(() => changedRows(rows, decode(original)), [rows, original]);
  // Saving only requires edited tasks to pass validation.
  const saveErrors = useMemo(
    () => changed.flatMap((i) => problems(rows[i]).map((e) => `Task ${i + 1}: ${e}`)),
    [changed, rows],
  );
  const selectedStep =
    selected?.kind === "step" ? row.dataset_task.steps.find((s) => s.step_id === selected.id) : null;
  const selectedFact =
    selected?.kind === "fact"
      ? row.blueprint.dependencies.find((d) => d.dependency_id === selected.id)
      : null;
  const currentInspection = useMemo(() => inspection ?? {
    generation: { label, artifacts: [], metadata: {}, warnings: [] }, data: original,
  }, [inspection, label, original]);
  function load(data: unknown, name: string, isMounted: boolean, rev = "", file = "", generation?: Generation, readOnly = false, generationOnly = false) {
    nativeSource.current = null;
    setNativeLinked(false);
    records(data);
    const complete = !generationOnly && finalDataset(data);
    setInspection({ generation: generation ?? { label: name, artifacts: [], metadata: {}, warnings: [] }, data });
    setFinalAvailable(complete);
    setView(complete ? "dataset" : "generation");
    setReadOnlySource(readOnly);
    if (!complete) return;
    const parsed = decode(data);
    setHistory({ past: [], rows: parsed, future: [] });
    setOriginal(data);
    setBaseline(JSON.stringify(parsed));
    setLabel(name);
    setMounted(isMounted);
    setRevision(rev);
    setSourcePath(file);
    setTaskIndex(0);
    setSelected({ kind: "step", id: parsed[0].dataset_task.steps[0].step_id });
    setViewVersion((v) => v + 1);
  }
  useEffect(() => {
    if (!localServer) return;
    void api("dataset")
      .then((d) => {
        if (!d.mounted) return;
        const outcome = recovered ? reconcileDraft(recovered, d.path) : "load";
        if (outcome === "load") {
          load(d.data, d.label, !d.readOnly, d.revision, d.readOnly ? "" : d.path, d.generation, d.readOnly, d.generationOnly);
        } else if (outcome === "keep") {
          setInspection({ generation: d.generation, data: d.data });
        } else if (outcome === "mismatch")
          setMessage({
            text: `Restored unsaved edits for ${recovered!.sourcePath || recovered!.label}, not the dataset this server mounts (${d.path}). Save only writes to a file whose contents match what you opened.`,
            error: true,
          });
      })
      .catch((e) => setMessage({ text: String(e), error: true }));
  }, []);
  useEffect(() => {
    let cancelled = false;
    void api("capabilities")
      .then((capabilities) => {
        if (cancelled) return;
        setLlm(capabilities.llm === true);
        setLlmError(capabilities.llm_error ?? "");
      })
      .catch(() => {
        if (cancelled) return;
        setLlm(false);
        setLlmError("LLM drafting is unavailable because no configured backend could be reached.");
      })
      .finally(() => { if (!cancelled) setLlmLoading(false); });
    return () => { cancelled = true; };
  }, []);
  useEffect(() => {
    if (!localServer || !finalAvailable) return;
    let cancelled = false;
    setCatalogLoading(true);
    // Typing in the state or environment editors changes the key per keystroke; wait for a pause.
    const timer = setTimeout(
      () =>
        void api("catalog", JSON.parse(environmentKey))
          .then((d) => {
            if (cancelled) return;
            setCatalog(d.servers);
            setActiveServers(d.active_servers ?? []);
            setEnvironmentErrors(d.environment_errors ?? []);
            setDomain(d.domain);
          })
          .catch((e) => {
            if (!cancelled) {
              setCatalog([]);
              setActiveServers([]);
              setEnvironmentErrors([]);
              setMessage({ text: `Tool catalog unavailable: ${e}`, error: true });
            }
          })
          .finally(() => {
            if (!cancelled) setCatalogLoading(false);
          }),
      catalogDelay.current,
    );
    catalogDelay.current = CATALOG_DEBOUNCE_MS;
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [environmentKey, finalAvailable]);
  useEffect(() => {
    if (!finalAvailable) return;
    const snapshot: CachedDraft = {
      readOnlySource,
      rows,
      original,
      baseline,
      label,
      mounted,
      revision,
      taskIndex,
      selected,
      sourcePath,
    };
    pendingDraft.current = snapshot;
    // Serializing the whole dataset per change is costly, so coalesce writes.
    const timer = setTimeout(flushDraft, 500);
    const fn = (e: BeforeUnloadEvent) => {
      flushDraft();
      if (dirty) {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", fn);
    window.addEventListener("pagehide", flushDraft);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("beforeunload", fn);
      window.removeEventListener("pagehide", flushDraft);
    };
  }, [dirty, rows, original, baseline, label, mounted, revision, taskIndex, selected, sourcePath, finalAvailable, readOnlySource]);
  function flushDraft() {
    const draft = pendingDraft.current;
    if (!draft) return;
    pendingDraft.current = null;
    if (writeDraft(draft)) draftWarned.current = false;
    else if (!draftWarned.current) {
      draftWarned.current = true;
      setMessage({
        text: "Unsaved edits cannot be kept for recovery after a reload (browser storage is full or unavailable). Save before closing this tab.",
        error: true,
      });
    }
  }
  function update(next: Row, group?: string) {
    const merge = group && grouped.current.key === group && Date.now() - grouped.current.time < 1200;
    grouped.current = { key: group ?? "", time: Date.now() };
    setHistory((h) => ({
      past: merge ? h.past : [...h.past, h.rows].slice(-60),
      rows: h.rows.map((r, i) => (i === taskIndex ? next : r)),
      future: [],
    }));
    setMessage(null);
  }
  function undo() {
    grouped.current.key = "";
    setHistory((h) =>
      h.past.length
        ? { past: h.past.slice(0, -1), rows: h.past[h.past.length - 1], future: [h.rows, ...h.future] }
        : h,
    );
  }
  function redo() {
    grouped.current.key = "";
    setHistory((h) =>
      h.future.length ? { past: [...h.past, h.rows], rows: h.future[0], future: h.future.slice(1) } : h,
    );
  }
  function abandon() {
    // Restore the snapshot exactly; schema parsing can reorder keys and mark it dirty again.
    const restored = JSON.parse(baseline) as Row[];
    grouped.current = { key: "", time: 0 };
    setHistory({ past: [], rows: restored, future: [] });
    setSelected({ kind: "step", id: restored[taskIndex].dataset_task.steps[0].step_id });
    setViewVersion((v) => v + 1);
    setLink(null);
    setAdding(false);
    setDeleteId(null);
    setDraft(emptyDraft);
    setChecksText("[]");
    setReads([]);
    setDialogError("");
    setAbandonOpen(false);
    setPendingChecks(false);
    setPendingState(false);
    setMessage({ text: "All pending edits abandoned. Restored the last opened or saved dataset." });
  }
  useEffect(() => {
    const fn = (e: KeyboardEvent) => {
      if (
        view === "dataset" && (e.ctrlKey || e.metaKey) &&
        e.key.toLowerCase() === "z" &&
        !(
          e.target instanceof HTMLInputElement ||
          e.target instanceof HTMLTextAreaElement ||
          (e.target as HTMLElement)?.isContentEditable
        )
      ) {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      }
    };
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, [view]);
  function encoded() {
    if (Array.isArray(original)) return rows;
    if (original && typeof original === "object" && "rows" in original) return { ...original, rows };
    return rows[0];
  }
  function download() {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(encoded(), null, 2) + "\n"], { type: "application/json" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = `${label.replace(/\.json$/, "").replace(/[^\w.-]/g, "-")}.edited.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setMessage({
      text: "Dataset downloaded.",
    });
  }
  async function importFile(file: File | null, handle?: NativeFileHandle) {
    if (!file) return;
    if (dirty && !window.confirm("Opening another file replaces pending edits. Continue?")) return;
    setBusy(true);
    try {
      const data = await importDataset(file);
      load(data, file.name, false, "", "", undefined, file.name.toLowerCase().endsWith(".parquet"));
      if (handle && file.name.toLowerCase().endsWith(".json")) {
        nativeSource.current = { handle, text: await file.text() };
        setNativeLinked(true);
      }
      setMessage(null);
    } catch (error) {
      setMessage({ text: `Cannot open dataset: ${error}`, error: true });
    } finally {
      setBusy(false);
    }
  }
  async function importFolder(files: File[]) {
    if (dirty && !window.confirm("Opening another run replaces pending edits. Continue?")) return;
    setBusy(true);
    try {
      const source = await importRunFolder(files);
      load(source.data, source.generation.label, false, "", "", source.generation, source.parquet);
      setInspection(source);
      setMessage(null);
    } catch (error) {
      setMessage({ text: `Cannot open run folder: ${error}`, error: true });
    } finally {
      setBusy(false);
    }
  }
  async function saveDataset() {
    if (saveErrors.length) {
      setMessage({
        text: `Cannot save the edited tasks:\n${saveErrors.join("\n")}`,
        error: true,
      });
      return;
    }
    setBusy(true);
    setDialogError("");
    try {
      const data = encoded();
      if (!nativeSource.current) {
        const handle = await pickNativeFile(true);
        if (!handle)
          throw Error("This browser cannot save in place. Use Download JSON to save your edits.");
        const text = await (await handle.getFile()).text();
        if (JSON.stringify(JSON.parse(text)) !== JSON.stringify(original))
          throw Error(
            "This file does not match the dataset you opened, or it changed on disk. Choose the original file. Your edits are still in the viewer.",
          );
        nativeSource.current = { handle, text };
      }
      const target = nativeSource.current;
      if (
        target.handle.requestPermission &&
        await target.handle.requestPermission({ mode: "readwrite" }) !== "granted"
      )
        throw Error("Write permission was not granted. Your edits are still in the viewer.");
      await saveNativeFile(target, data);
      setNativeLinked(true);
      setBaseline(JSON.stringify(rows));
      setOriginal(data);
      setLabel(target.handle.name);
      setMessage({ text: `Saved changes to ${target.handle.name}` });
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return;
      setMessage({ text: String(e), error: true });
      setDialogError(String(e));
    } finally {
      setBusy(false);
    }
  }
  function move(id: string, offset: number) {
    try {
      const ids = row.dataset_task.steps.map((s) => s.step_id);
      const i = ids.indexOf(id);
      [ids[i], ids[i + offset]] = [ids[i + offset], ids[i]];
      update(reorder(row, ids));
    } catch (e) {
      setMessage({ text: String(e), error: true });
    }
  }
  function openLink(source = 1, target = 2, fact = "new") {
    setLink({ source: String(source), target: String(target), fact, text: "" });
    setDialogError("");
  }
  function openAdd() {
    setAfter(
      String(selectedStep ? row.dataset_task.steps.indexOf(selectedStep) + 1 : row.dataset_task.steps.length),
    );
    setDraft(emptyDraft);
    setChecksText("[]");
    setReads([]);
    setDialogError("");
    setAdding(true);
  }
  return (
    <div className="app">
      <header className="topbar">
        <Group gap="sm">
          <div className="mark">◈</div>
          <div>
            <Text fw={700} size="sm">
              MEMORY
            </Text>
            <Text size="xs" c="dimmed">
              Dataset viewer
            </Text>
          </div>
          <Divider orientation="vertical" mx="md" />
          <div role="region" aria-label="Dataset file">
            <Text size="sm" fw={500} style={{ overflowWrap: "anywhere" }}>
              {currentInspection.generation.label}
            </Text>
            <Text size="xs" c="dimmed">
              {finalAvailable ? `${rows.length} task${rows.length === 1 ? "" : "s"}` : "Generation artifacts"}
            </Text>
          </div>
        </Group>
        <NativeDatasetPicker disabled={busy} onFile={(file, handle) => void importFile(file, handle)}
          onFolder={(files) => void importFolder(files)} onError={(error) => setMessage({ text: String(error), error: true })} />
      </header>
      <Tabs className="view-tabs" value={view} onChange={(value) => value && setView(value)}>
        <Tabs.List aria-label="Dataset views">
          <Tabs.Tab value="dataset" disabled={!finalAvailable}>View &amp; Edit Dataset</Tabs.Tab>
          <Tabs.Tab value="generation">Generation Pipeline Details</Tabs.Tab>
        </Tabs.List>
      </Tabs>
      {view === "dataset" && (
        <Group className="dataset-actions" gap="xs" role="toolbar" aria-label="Dataset actions">
          <Button size="xs" variant="default" disabled={!history.past.length} onClick={undo}>
            Undo
          </Button>
          <Button size="xs" variant="default" disabled={!history.future.length} onClick={redo}>
            Redo
          </Button>
          <Button size="xs" variant="subtle" color="red" disabled={busy || !(dirty || pendingChecks || pendingState)} onClick={() => setAbandonOpen(true)}>
            Abandon all changes
          </Button>
          <Button size="xs" variant="default" onClick={download}>
            Download JSON
          </Button>
          <Button size="xs" loading={busy} disabled={readOnlySource || !dirty} onClick={() => void saveDataset()}>
            Save dataset
          </Button>
          {dirty ? (
            <Text size="sm" c="orange" role="status">Unsaved edits</Text>
          ) : (
            <Badge size="xs" variant="dot" color={sourcePath || nativeLinked ? "teal" : "gray"}>
              {sourcePath || nativeLinked ? "Saved" : "Source not linked"}
            </Badge>
          )}
        </Group>
      )}
      {!finalAvailable && <Alert className="notice" color="blue">
        No editable final dataset is available in this source. Inspect its generation rows and stage artifacts below.
      </Alert>}
      {readOnlySource && finalAvailable && view === "dataset" && <Alert className="notice" color="blue">
        You've opened a parquet dataset, which are currently read-only. You can save a copy of the modified dataset in json format.
      </Alert>}
      {message && (
        <Alert
          className="notice"
          color={message.error ? "red" : "teal"}
          withCloseButton
          onClose={() => setMessage(null)}
          style={{ whiteSpace: "pre-wrap", maxHeight: 180, overflow: "auto" }}
        >
          {message.text}
        </Alert>
      )}
      {view === "generation" ? <GenerationView key={currentInspection.generation.id ?? currentInspection.generation.label}
        inspection={currentInspection} artifact={currentInspection.artifact ?? ((file) => api("artifact", { id: currentInspection.generation.id, path: file }))} /> : null}
      <div className="workspace" key={viewVersion} style={{ display: view === "dataset" ? "flex" : "none" }}>
        <aside className="sidebar">
          <Text className="eyebrow">Select a Task</Text>
          <Select
            mt="sm"
            aria-label="Task"
            searchable
            value={String(taskIndex)}
            data={rows.map((r, i) => ({ value: String(i), label: `${i + 1}. ${r.dataset_task.title}` }))}
            onChange={(v) => {
              if (v === null) return;
              setTaskIndex(Number(v));
              setSelected({ kind: "step", id: rows[Number(v)].dataset_task.steps[0].step_id });
            }}
          />
          <Group justify="space-between" mt="xl" mb="sm">
            <Text className="eyebrow">Step sequence</Text>
            <Badge variant="light" color="gray">
              {row.dataset_task.steps.length}
            </Badge>
          </Group>
          <div className="step-list">
            {row.dataset_task.steps.map((step, i) => (
              <div
                key={step.step_id}
                className={`step-item ${selectedStep?.step_id === step.step_id ? "active" : ""}`}
              >
                <button
                  className="step-select"
                  onClick={() => {
                    setSelected({ kind: "step", id: step.step_id });
                    setTab("graph");
                  }}
                >
                  <span className="step-number">{String(i + 1).padStart(2, "0")}</span>
                  <span>
                    {step.name}
                    <small>
                      {row.blueprint.step_briefs[i]?.read_dependency_ids.length ?? 0} reads ·{" "}
                      {row.blueprint.step_briefs[i]?.write_dependency_ids.length ?? 0} writes
                    </small>
                  </span>
                </button>
                <Group gap={3} className="step-actions">
                  <Button
                    aria-label={`Move step ${i + 1} up`}
                    size="compact-xs"
                    variant="subtle"
                    disabled={i === 0}
                    onClick={() => move(step.step_id, -1)}
                  >
                    ↑
                  </Button>
                  <Button
                    aria-label={`Move step ${i + 1} down`}
                    size="compact-xs"
                    variant="subtle"
                    disabled={i === row.dataset_task.steps.length - 1}
                    onClick={() => move(step.step_id, 1)}
                  >
                    ↓
                  </Button>
                  <Button
                    aria-label={`Delete step ${i + 1}`}
                    size="compact-xs"
                    color="red"
                    variant="subtle"
                    disabled={row.dataset_task.steps.length <= 2}
                    onClick={() => setDeleteId(step.step_id)}
                  >
                    ×
                  </Button>
                </Group>
              </div>
            ))}
          </div>
          <Button fullWidth mt="md" variant="default" onClick={openAdd}>
            + Add step
          </Button>
        </aside>
        <main className="main">
          <div className="task-heading">
            <Group justify="space-between" align="start">
              <div>
                <Text className="eyebrow">Task dependency map</Text>
                <Title order={2} mt={6}>
                  {row.dataset_task.title}
                </Title>
                <Text c="dimmed" size="sm" mt={6} lineClamp={2}>
                  {row.dataset_task.description}
                </Text>
              </div>
              <Button variant="light" size="sm" onClick={() => openLink()}>
                + Memory dependency
              </Button>
            </Group>
            <Group mt="md" gap="xs">
              <Badge variant="light" color="teal">
                {row.dataset_task.steps.length} steps
              </Badge>
              <Badge variant="light" color="orange">
                {row.blueprint.dependencies.length} facts
              </Badge>
              <Badge variant="light" color="gray">
                {row.blueprint.dependencies.reduce((n, d) => n + d.read_in_step_indices.length, 0)} recalls
              </Badge>
            </Group>
          </div>
          <Tabs value={tab} onChange={setTab} className="main-tabs">
            <Tabs.List px="lg">
              <Tabs.Tab value="graph">Fact flow</Tabs.Tab>
              <Tabs.Tab value="environment">Task environment</Tabs.Tab>
            </Tabs.List>
            <Tabs.Panel value="graph" className="graph-panel">
              <Graph
                key={row.dataset_task.task_id}
                row={row}
                selected={selected}
                onSelect={setSelected}
                onConnect={openLink}
              />
            </Tabs.Panel>
            <Tabs.Panel value="environment" className="content-panel">
              <EnvironmentInspector
                key={row.dataset_task.task_id}
                row={row}
                catalog={catalog}
                domain={domain}
                activeServers={activeServers}
                errors={environmentErrors}
                loading={catalogLoading}
                update={update}
                onPendingChange={setPendingState}
              />
            </Tabs.Panel>
          </Tabs>
        </main>
        {tab === "graph" && (
          <aside className={`inspector${inspectorOpen ? "" : " inspector-collapsed"}`} aria-label="Inspector">
            <Group justify="space-between" wrap="nowrap" mb={inspectorOpen ? "lg" : 0}>
              {inspectorOpen && <Text className="eyebrow">Inspector</Text>}
              <Group gap="xs" wrap="nowrap">
                {inspectorOpen && (selectedStep || selectedFact) && (
                  <Button size="compact-xs" variant="default" onClick={() => setInspectorEditing((editing) => !editing)}>
                    {inspectorEditing ? "Read view" : "Edit"}
                  </Button>
                )}
                <Button size="compact-sm" variant="subtle"
                  aria-label={inspectorOpen ? "Hide Inspector" : "Show Inspector"}
                  title={inspectorOpen ? "Hide Inspector" : "Show Inspector"}
                  aria-expanded={inspectorOpen} aria-controls="graph-inspector-content"
                  onClick={() => setInspectorOpen((open) => !open)}>
                  {inspectorOpen ? ">>" : "<<"}
                </Button>
              </Group>
            </Group>
            <div id="graph-inspector-content" hidden={!inspectorOpen}>
              {selectedStep ? (
                <StepInspector
                  key={JSON.stringify([taskIndex, row.dataset_task.task_id, selectedStep.step_id])}
                  row={row}
                  id={selectedStep.step_id}
                  editing={inspectorEditing}
                  onPendingChange={setPendingChecks}
                  update={update}
                />
              ) : selectedFact ? (
                <FactInspector
                  key={selectedFact.dependency_id}
                  row={row}
                  id={selectedFact.dependency_id}
                  editing={inspectorEditing}
                  onSelectStep={(id) => setSelected({ kind: "step", id })}
                  update={update}
                />
              ) : (
                <Text size="sm" c="dimmed">
                  Select a step or memory fact to inspect it.
                </Text>
              )}
            </div>
          </aside>
        )}
      </div>
      <Modal opened={abandonOpen} onClose={() => setAbandonOpen(false)} title="Abandon all changes?">
        <Stack>
          <Text size="sm">
            Restore every task to the last opened or saved version. This clears pending edits and undo/redo
            history. The dataset file on disk stays as it is.
          </Text>
          <Group justify="flex-end">
            <Button variant="default" onClick={() => setAbandonOpen(false)}>
              Keep editing
            </Button>
            <Button color="red" onClick={abandon}>
              Abandon all changes
            </Button>
          </Group>
        </Stack>
      </Modal>
      <Modal opened={!!link} onClose={() => setLink(null)} title="Connect a memory dependency" size="lg">
        {link && (
          <Stack>
            <Select
              label="Established in step"
              value={link.source}
              data={row.dataset_task.steps
                .slice(0, -1)
                .map((s, i) => ({ value: String(i + 1), label: `${i + 1}. ${s.name}` }))}
              onChange={(v) =>
                v &&
                setLink({
                  ...link,
                  source: v,
                  fact: "new",
                  target: String(Math.max(Number(link.target), Number(v) + 1)),
                })
              }
            />
            <Select
              label="Recalled in step"
              value={link.target}
              data={row.dataset_task.steps.map((s, i) => ({
                value: String(i + 1),
                label: `${i + 1}. ${s.name}`,
                disabled: i + 1 <= Number(link.source),
              }))}
              onChange={(v) => v && setLink({ ...link, target: v })}
            />
            <Select
              label="Memory fact"
              value={link.fact}
              data={[
                { value: "new", label: "Define a new fact" },
                ...row.blueprint.dependencies
                  .filter((d) => d.written_in_step_index === Number(link.source))
                  .map((d) => ({ value: d.dependency_id, label: d.fact })),
              ]}
              onChange={(v) => v && setLink({ ...link, fact: v })}
            />
            {link.fact === "new" && (
              <Textarea
                label="Canonical fact"
                minRows={3}
                value={link.text}
                onChange={(e) => setLink({ ...link, text: e.target.value })}
              />
            )}
            {dialogError && <Alert color="red">{dialogError}</Alert>}
            <Button
              onClick={() => {
                try {
                  update(
                    connect(
                      row,
                      Number(link.source),
                      Number(link.target),
                      link.fact === "new" ? null : link.fact,
                      link.text,
                    ),
                  );
                  setLink(null);
                } catch (e) {
                  setDialogError(String(e));
                }
              }}
            >
              Connect fact
            </Button>
          </Stack>
        )}
      </Modal>
      <Modal
        opened={adding}
        onClose={() => {
          if (!busy) setAdding(false);
        }}
        title="Add a task step"
        size="lg"
      >
        <Stack>
          <Select
            label="Insert after"
            value={after}
            data={row.dataset_task.steps.map((s, i) => ({
              value: String(i + 1),
              label: `${i + 1}. ${s.name}`,
            }))}
            onChange={(v) => {
              if (v) {
                setAfter(v);
                setReads([]);
              }
            }}
          />
          <MultiSelect
            searchable
            label="Facts this step recalls"
            description="Choose at least one fact established before this position."
            data={row.blueprint.dependencies
              .filter((d) => d.written_in_step_index <= Number(after))
              .map((d) => ({ value: d.dependency_id, label: d.fact }))}
            value={reads}
            onChange={setReads}
          />
          <Textarea
            label="New step instruction"
            minRows={4}
            value={draft.instruction}
            onChange={(e) => setDraft({ ...draft, instruction: e.target.value })}
          />
          <Button
            variant="light"
            loading={busy}
            disabled={llmLoading || !llm || !draft.instruction.trim() || !reads.length}
            onClick={async () => {
              setBusy(true);
              setDialogError("");
              try {
                const result = draftSchema.parse(
                  await api("draft", {
                    instruction: draft.instruction,
                    previous_steps: row.dataset_task.steps
                      .slice(0, Number(after))
                      .map((s) => ({ name: s.name, instruction: s.workload.user_turns[0] })),
                    facts: row.blueprint.dependencies.filter((d) => reads.includes(d.dependency_id)),
                    tools: catalog
                      .map((s) => ({
                        name: s.name,
                        tools: s.tools.filter(
                          (t) =>
                            (!row.dataset_task.environment && activeServers.includes(s.name)) ||
                            row.dataset_task.environment?.mcp_servers.some(
                              (selected) =>
                                selected.name === s.name &&
                                (selected.tools == null || selected.tools.includes(t.name)),
                            ),
                        ),
                      }))
                      .filter((s) => s.tools.length),
                  }),
                );
                setDraft(result);
                setChecksText(JSON.stringify(result.checks, null, 2));
              } catch (e) {
                setDialogError(String(e));
              } finally {
                setBusy(false);
              }
            }}
          >
            Help draft metadata with LLM
          </Button>
          {!llm && (
            <Text size="xs" c="dimmed">
              {llmLoading ? "Checking LLM drafting availability…" : llmError || "LLM drafting is not configured on this server."} You can fill in the metadata
              below.
            </Text>
          )}
          <TextInput
            label="New step name"
            value={draft.name}
            onChange={(e) => setDraft({ ...draft, name: e.target.value })}
          />
          <Textarea
            label="New step summary"
            value={draft.summary}
            onChange={(e) => setDraft({ ...draft, summary: e.target.value })}
          />
          <Textarea
            label="New step key details"
            description="One per line"
            value={draft.key_details.join("\n")}
            onChange={(e) => setDraft({ ...draft, key_details: e.target.value.split("\n") })}
          />
          <JsonInput
            label="New step completion checks"
            description="At least two distinct outcome checks. LLM assistance can propose them."
            value={checksText}
            onChange={setChecksText}
            minRows={6}
            formatOnBlur
            autosize
            maxRows={14}
          />
          {dialogError && <Alert color="red">{dialogError}</Alert>}
          <Button
            disabled={busy}
            onClick={() => {
              try {
                const next = addStep(row, Number(after), { ...draft, checks: JSON.parse(checksText) }, reads);
                update(next);
                setSelected({ kind: "step", id: next.dataset_task.steps[Number(after)].step_id });
                setAdding(false);
              } catch (e) {
                setDialogError(String(e));
              }
            }}
          >
            Review complete · insert step
          </Button>
        </Stack>
      </Modal>
      <Modal opened={!!deleteId} onClose={() => setDeleteId(null)} title="Remove this step?">
        <Stack>
          <Text size="sm">
            This removes the instruction, matching brief and verifier, facts established here, and recalls
            from this step. Other steps may need new dependencies. You can undo the removal.
          </Text>
          <Button
            color="red"
            onClick={() => {
              if (!deleteId) return;
              try {
                update(removeStep(row, deleteId));
                setSelected(null);
                setDeleteId(null);
              } catch (e) {
                setMessage({ text: String(e), error: true });
              }
            }}
          >
            Remove step and affected facts
          </Button>
        </Stack>
      </Modal>
    </div>
  );
}
