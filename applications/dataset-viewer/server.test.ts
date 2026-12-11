/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createServer } from "vite";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { viewerApi, python, resolveApiKey, synthesize } from "./server";
import { demo } from "./src/demo";
import { connect, reorder } from "./src/model";

beforeEach(() => {
  vi.stubEnv("VIEWER_DOMAIN", "");
  vi.stubEnv("VIEWER_DOMAIN_MODULE", undefined);
  vi.stubEnv("VIEWER_SERVER_MAP", undefined);
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

const proposal = {
  name: "Draft",
  instruction: "Recall the earlier plan.",
  summary: "Review the plan.",
  key_details: [],
  checks: demo()[0].verifier!.steps[0].checks,
};
const draftResponse = () => ({
  ok: true,
  json: async () => ({ choices: [{ message: { content: JSON.stringify(proposal) } }] }),
});
const greenhouseSeed = JSON.parse(
  await fs.readFile(new URL("../../tests/fixtures/greenhouse.json", import.meta.url), "utf8"),
)[0].tool_state.greenhouse;

describe("local persistence and LLM boundary", () => {
  it("reports drafting capability without requiring a tool catalog or exposing credentials", async () => {
    vi.stubEnv("VIEWER_MODEL_CONFIG", undefined);
    vi.stubEnv("VIEWER_LLM_BASE_URL", undefined);
    vi.stubEnv("VIEWER_LLM_MODEL", undefined);
    vi.stubEnv("VIEWER_PYTHON", "/missing-python-for-capability-test");
    const server = await createServer({
      configFile: false,
      plugins: [viewerApi()],
      server: { host: "127.0.0.1", port: 0 },
    });
    await server.listen();
    const url = `${server.resolvedUrls!.local[0]}api/capabilities`;
    try {
      const unavailable = await fetch(url).then((response) => response.json());
      expect(unavailable.llm).toBe(false);
      expect(unavailable.llm_error).toContain("VIEWER_MODEL_CONFIG");
      vi.stubEnv("VIEWER_LLM_BASE_URL", "https://example.test/v1");
      vi.stubEnv("VIEWER_LLM_MODEL", "configured-model");
      vi.stubEnv("VIEWER_LLM_API_KEY", "capability-test-secret");
      const available = await fetch(url);
      expect(available.status).toBe(200);
      const text = await available.text();
      expect(JSON.parse(text)).toEqual({ llm: true });
      expect(text).not.toContain("capability-test-secret");
    } finally {
      await server.close();
    }
  });
  it("validates with Python, preserves envelopes, and detects concurrent file changes", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "dataset-viewer-"));
    const file = path.join(dir, "data.json");
    const original = { rows: demo(), run_metadata: { experiment: "retained" } };
    await fs.writeFile(file, JSON.stringify(original));
    vi.stubEnv("DATASET_PATH", file);
    const server = await createServer({
      configFile: false,
      plugins: [viewerApi()],
      server: { host: "127.0.0.1", port: 0 },
    });
    await server.listen();
    const base = server.resolvedUrls!.local[0];
    let sourceId = "";
    const post = (data: unknown, revision: string, origin?: string) =>
      fetch(`${base}api/save`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(origin ? { Origin: origin } : {}) },
        body: JSON.stringify({ data, revision, sourceId }),
      });
    try {
      const loaded = await fetch(`${base}api/dataset`).then((r) => r.json());
      sourceId = loaded.sourceId;
      original.rows[0].dataset_task.steps[0].workload.user_turns = ["A reviewed instruction."];
      const saved = await post(original, loaded.revision);
      expect(saved.status).toBe(200);
      expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual(original);
      const revision = (await saved.json()).revision;
      await fs.writeFile(file, JSON.stringify({ external: "change" }));
      expect((await post(original, revision)).status).toBe(409);
      expect((await post(original, revision, "https://untrusted.example")).status).toBe(400);
      expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual({ external: "change" });
    } finally {
      await server.close();
      await fs.rm(dir, { recursive: true, force: true });
    }
  }, 30000);
  it("rejects malformed graph edits before writing", async () => {
    const server = await createServer({
      configFile: false,
      plugins: [viewerApi()],
      server: { host: "127.0.0.1", port: 0 },
    });
    await server.listen();
    try {
      const rows = demo();
      rows[0].blueprint.dependencies[0].written_in_step_index = 4;
      const res = await fetch(`${server.resolvedUrls!.local[0]}api/validate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: rows }),
      });
      expect(res.status).toBe(400);
      expect((await res.json()).error).toContain("Invalid fact");
    } finally {
      await server.close();
    }
  });
  it.each([
    { label: "registered server", state: { greenhouse: greenhouseSeed } },
    { label: "renamed server", state: { "my-state-store": greenhouseSeed } },
    {
      label: "multiple server schemas",
      state: { greenhouse: greenhouseSeed, "fake-counter-instance": { counters: [{ id: 1, count: 7 }] } },
    },
  ])(
    "saves edited datasets with $label without renaming state",
    async ({ state }) => {
      const dir = await fs.mkdtemp(path.join(os.tmpdir(), "viewer-state-"));
      const file = path.join(dir, "data.json");
      const original = demo();
      original[0].tool_state = state;
      await fs.writeFile(file, JSON.stringify(original));
      vi.stubEnv("DATASET_PATH", file);
      vi.stubEnv("VIEWER_DOMAIN_MODULE", "tests.viewer_fixture:DOMAIN_REGISTRY");
      vi.stubEnv("PYTHONPATH", fileURLToPath(new URL("../../", import.meta.url)));
      const server = await createServer({
        configFile: false,
        plugins: [viewerApi()],
        server: { host: "127.0.0.1", port: 0 },
      });
      await server.listen();
      const base = server.resolvedUrls!.local[0];
      try {
        const source = await fetch(`${base}api/dataset`).then((r) => r.json());
        const catalogResponse = await fetch(`${base}api/catalog`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tool_state: state }),
        });
        expect(catalogResponse.status).toBe(200);
        const catalog = await catalogResponse.json();
        expect(catalog.active_servers.sort()).toEqual(Object.keys(state).sort());
        expect(catalog.environment_errors).toEqual([]);
        for (const [name, seed] of Object.entries(state)) {
          const definition = catalog.servers.find((s: { name: string }) => s.name === name);
          expect(Object.keys(definition.seed_schema.properties).sort()).toEqual(Object.keys(seed).sort());
        }
        const edited = reorder(connect(original[0], 1, 3, "dep-owner", ""), [
          "step-1",
          "step-3",
          "step-2",
          "step-4",
        ]);
        edited.dataset_task.steps[0].workload.user_turns = [
          "A revised instruction using the existing environment.",
        ];
        const data = [edited];
        const response = await fetch(`${base}api/save`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ data, sourceId: source.sourceId, revision: source.revision }),
        });
        expect(await response.json()).not.toHaveProperty("error");
        expect(response.status).toBe(200);
        const saved = JSON.parse(await fs.readFile(file, "utf8"));
        expect(saved).toEqual(data);
        expect(saved[0].tool_state).toEqual(original[0].tool_state);
      } finally {
        await server.close();
        await fs.rm(dir, { recursive: true, force: true });
      }
    },
    30000,
  );
  it("rejects missing or invalid seeds without replacing the source or ignoring a current seed", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "viewer-invalid-state-"));
    const file = path.join(dir, "data.json");
    const original = demo();
    const content = JSON.stringify(original);
    await fs.writeFile(file, content);
    vi.stubEnv("DATASET_PATH", file);
    const server = await createServer({
      configFile: false,
      plugins: [viewerApi()],
      server: { host: "127.0.0.1", port: 0 },
    });
    await server.listen();
    const base = server.resolvedUrls!.local[0];
    try {
      const source = await fetch(`${base}api/dataset`).then((r) => r.json());
      for (const [state, error] of [
        [{}, "Initial state for MCP server 'greenhouse' is missing"],
        [{ "renamed-greenhouse": { species: [] } }, "Invalid tool_state.renamed-greenhouse"],
        [
          {
            greenhouse: { species: [] },
            "renamed-greenhouse": greenhouseSeed,
          },
          "Invalid tool_state.greenhouse",
        ],
      ] as const) {
        const data = structuredClone(original);
        data[0].tool_state = state;
        if (!Object.keys(state).length)
          data[0].dataset_task.environment = { mcp_servers: [{ name: "greenhouse", tools: null }] };
        const response = await fetch(`${base}api/save`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ data, sourceId: source.sourceId, revision: source.revision }),
        });
        expect(response.status).toBe(400);
        expect((await response.json()).error).toContain(error);
        expect(await fs.readFile(file, "utf8")).toBe(content);
      }
    } finally {
      await server.close();
      await fs.rm(dir, { recursive: true, force: true });
    }
  }, 30000);
  it("keeps provider credentials on the server and checks the returned proposal", async () => {
    vi.stubEnv("VIEWER_MODEL_CONFIG", "");
    vi.stubEnv("VIEWER_LLM_BASE_URL", "https://provider.example/v1");
    vi.stubEnv("VIEWER_LLM_MODEL", "configured-model");
    vi.stubEnv("VIEWER_LLM_API_KEY", "test-credential");
    const mock = vi.fn().mockResolvedValue(draftResponse());
    vi.stubGlobal("fetch", mock);
    const context = { instruction: "Review the plan.", facts: ["Maya owns the release."], tools: ["read_notes"] };
    expect(await synthesize(context)).toEqual(proposal);
    expect(mock.mock.calls[0][1].headers.Authorization).toBe("Bearer test-credential");
    // This provider's JSON-mode validation requires the lowercase token.
    const request = JSON.parse(mock.mock.calls[0][1].body);
    expect(request.messages.find((message: { role: string }) => message.role === "user").content).toContain(
      "json",
    );
    expect(request.messages.find((message: { role: string }) => message.role === "user").content).toContain(
      JSON.stringify(context),
    );
    mock.mockResolvedValue({ ok: true, json: async () => ({ choices: [{ message: { content: "{}" } }] }) });
    await expect(synthesize({})).rejects.toThrow();
  });
});

describe("repository model setups", () => {
  it.each([
    {
      preset: "model.yaml",
      key: "EXAMPLE_API_KEY",
      model: "example-model",
      parameters: { max_tokens: 128000, reasoning_effort: "medium" },
    },
    {
      preset: "alternate.yaml",
      key: "ALTERNATE_API_KEY",
      model: "alternate-model",
      parameters: { temperature: 0.5 },
    },
  ])("uses $preset instead of the legacy endpoint/model/key", async ({ preset, key, model, parameters }) => {
    vi.stubEnv("VIEWER_MODEL_CONFIG", `applications/dataset-viewer/fixtures/${preset}`);
    vi.stubEnv("VIEWER_LLM_BASE_URL", "https://ignored.example/v1");
    vi.stubEnv("VIEWER_LLM_MODEL", "ignored-model");
    vi.stubEnv("VIEWER_LLM_API_KEY", "ignored-credential");
    vi.stubEnv(key, "configured-credential");
    const timeout = vi.spyOn(AbortSignal, "timeout");
    const mock = vi.fn().mockResolvedValue(draftResponse());
    vi.stubGlobal("fetch", mock);
    expect(await synthesize({ instruction: "Review the plan." })).toEqual(proposal);
    const [url, request] = mock.mock.calls[0];
    expect(url).toBe("https://provider.example/v1/chat/completions");
    expect(request.headers.Authorization).toBe("Bearer configured-credential");
    const body = JSON.parse(request.body);
    expect(body).toMatchObject({
      model,
      ...parameters,
      response_format: { type: "json_object" },
    });
    const userMessage = body.messages.find((message: { role: string }) => message.role === "user").content;
    expect(userMessage).toContain("json");
    expect(userMessage).toContain(JSON.stringify({ instruction: "Review the plan." }));
    expect(timeout).toHaveBeenCalledWith(300000);
  });

  it("supports absolute setup paths, provider headers, and provider overrides of extra_body", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "viewer-model-"));
    const file = path.join(dir, "model.yaml");
    await fs.writeFile(
      file,
      JSON.stringify({
        provider: {
          name: "local",
          endpoint: "http://127.0.0.1:9999/v1/",
          extra_headers: { "X-Project": "viewer" },
          extra_body: { reasoning_effort: "medium" },
        },
        model: {
          alias: "local",
          model: "local-model",
          provider: "local",
          inference_parameters: {
            temperature: 0.2,
            top_p: 0.9,
            max_tokens: 2048,
            timeout: 17,
            extra_body: { reasoning_effort: "low", seed: 42 },
          },
        },
      }),
    );
    vi.stubEnv("VIEWER_MODEL_CONFIG", file);
    vi.stubEnv("VIEWER_LLM_API_KEY", "ignored-credential");
    const timeout = vi.spyOn(AbortSignal, "timeout");
    const mock = vi.fn().mockResolvedValue(draftResponse());
    vi.stubGlobal("fetch", mock);
    try {
      await synthesize({});
      const [url, request] = mock.mock.calls[0];
      expect(url).toBe("http://127.0.0.1:9999/v1/chat/completions");
      expect(request.headers).toEqual({ "Content-Type": "application/json", "X-Project": "viewer" });
      expect(JSON.parse(request.body)).toMatchObject({
        temperature: 0.2,
        top_p: 0.9,
        max_tokens: 2048,
        reasoning_effort: "medium",
        seed: 42,
      });
      expect(timeout).toHaveBeenCalledWith(17000);
    } finally {
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  it("reports missing credentials and files without losing the catalog or exposing credentials", async () => {
    vi.stubEnv("VIEWER_MODEL_CONFIG", "applications/dataset-viewer/fixtures/model.yaml");
    vi.stubEnv("EXAMPLE_API_KEY", "");
    vi.stubEnv("VIEWER_LLM_BASE_URL", "https://ignored.example/v1");
    vi.stubEnv("VIEWER_LLM_MODEL", "ignored-model");
    vi.stubEnv("VIEWER_LLM_API_KEY", "ignored-credential");
    const server = await createServer({
      configFile: false,
      plugins: [viewerApi()],
      server: { host: "127.0.0.1", port: 0 },
    });
    await server.listen();
    const catalog = () => fetch(`${server.resolvedUrls!.local[0]}api/catalog`).then((r) => r.json());
    try {
      const missing = await catalog();
      expect(missing.llm).toBe(false);
      expect(missing.llm_error).toContain("Set EXAMPLE_API_KEY");
      expect(missing.servers.length).toBeGreaterThan(0);
      await expect(synthesize({})).rejects.toThrow("Set EXAMPLE_API_KEY");
      vi.stubEnv("EXAMPLE_API_KEY", "server-only-credential");
      const ready = await catalog();
      expect(ready.llm).toBe(true);
      expect(JSON.stringify(ready)).not.toContain("server-only-credential");
      vi.stubEnv("VIEWER_MODEL_CONFIG", "configs/no-such-setup.yaml");
      const badFile = await catalog();
      expect(badFile.llm).toBe(false);
      expect(badFile.llm_error).toContain("Unable to read model setup");
      expect(badFile.servers.length).toBeGreaterThan(0);
    } finally {
      await server.close();
    }
  }, 30000);
  it.each([
    ["an interpreter that does not exist", "/nonexistent/python"],
    ["an interpreter that exits before reading its input", process.execPath],
  ])("reports a failed Python bridge without crashing for %s", async (_label, interpreter) => {
    vi.stubEnv("VIEWER_PYTHON", interpreter);
    await expect(python("validate", [{ padding: "x".repeat(8 * 1024 * 1024) }])).rejects.toThrow();
  });
  it("saves a dataset with pre-existing viewer-rule violations until those tasks are edited", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "dataset-viewer-scope-"));
    const file = path.join(dir, "data.json");
    const rows = [...demo(), ...demo()];
    rows[1].dataset_task.steps[1].workload.user_turns = [" "];
    await fs.writeFile(file, JSON.stringify(rows));
    vi.stubEnv("DATASET_PATH", file);
    const server = await createServer({
      configFile: false,
      plugins: [viewerApi()],
      server: { host: "127.0.0.1", port: 0 },
    });
    await server.listen();
    const base = server.resolvedUrls!.local[0];
    const save = (data: unknown, revision: string, sourceId: string) =>
      fetch(`${base}api/save`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data, revision, sourceId }),
      });
    try {
      const source = await fetch(`${base}api/dataset`).then((r) => r.json());
      const edited = structuredClone(rows);
      edited[0].dataset_task.title = "Edited first task";
      const ok = await save(edited, source.revision, source.sourceId);
      expect(ok.status).toBe(200);
      const next = (await ok.json()).revision;
      const bad = structuredClone(edited);
      bad[1].dataset_task.title = "Edited the invalid task";
      const refused = await save(bad, next, source.sourceId);
      expect(refused.status).toBe(400);
      expect((await refused.json()).error).toContain("Task 2: Step 2: name and instruction are required.");
      expect(JSON.parse(await fs.readFile(file, "utf8"))).toEqual(edited);
    } finally {
      await server.close();
      await fs.rm(dir, { recursive: true, force: true });
    }
  }, 60000);
  it("runs Python once for identical catalog requests and once for the model config", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "dataset-viewer-spawns-"));
    const log = path.join(dir, "spawns.log");
    const wrapper = path.join(dir, "python");
    const real = fileURLToPath(new URL("../../.venv/bin/python", import.meta.url));
    await fs.writeFile(wrapper, `#!/bin/sh\necho "$2" >> "${log}"\nexec "${real}" "$@"\n`, { mode: 0o755 });
    vi.stubEnv("VIEWER_PYTHON", wrapper);
    vi.stubEnv("VIEWER_MODEL_CONFIG", "applications/dataset-viewer/fixtures/model.yaml");
    const server = await createServer({
      configFile: false,
      plugins: [viewerApi()],
      server: { host: "127.0.0.1", port: 0 },
    });
    await server.listen();
    const post = (body: unknown) =>
      fetch(`${server.resolvedUrls!.local[0]}api/catalog`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }).then((r) => r.json());
    const spawned = async () =>
      (await fs.readFile(log, "utf8").catch(() => "")).split("\n").filter(Boolean).sort();
    try {
      const same = { tool_state: { greenhouse: greenhouseSeed } };
      const results = await Promise.all([post(same), post(same), post(same)]);
      await post(same);
      expect(results[1]).toEqual(results[0]);
      expect(await spawned()).toEqual(["catalog", "model-config"]);
      await post({ tool_state: { "other-greenhouse": greenhouseSeed } });
      await post({ tool_state: { "other-greenhouse": greenhouseSeed } });
      expect(await spawned()).toEqual(["catalog", "catalog", "model-config"]);
    } finally {
      await server.close();
      await fs.rm(dir, { recursive: true, force: true });
    }
  }, 60000);
  describe("model setup credentials", () => {
    const literal = "sk-Literal_secret.value-123";
    it("resolves an environment variable, else a plaintext key, and names only environment variables in errors", () => {
      vi.stubEnv("VIEWER_TEST_KEY", "from-environment");
      vi.stubEnv("VIEWER_UNSET_KEY", "");
      expect(resolveApiKey(undefined)).toBeUndefined();
      expect(resolveApiKey("VIEWER_TEST_KEY")).toBe("from-environment");
      expect(resolveApiKey(literal)).toBe(literal);
      expect(() => resolveApiKey("VIEWER_UNSET_KEY")).toThrow("Set VIEWER_UNSET_KEY");
    });
    it("never returns a plaintext key to the browser, and still sends it to the provider", async () => {
      const dir = await fs.mkdtemp(path.join(os.tmpdir(), "dataset-viewer-key-"));
      const file = path.join(dir, "setup.yaml");
      await fs.writeFile(
        file,
        JSON.stringify({
          provider: { name: "local", endpoint: "http://127.0.0.1:9999/v1/", api_key: literal },
          model: { alias: "local", model: "local-model", provider: "local" },
        }),
      );
      vi.stubEnv("VIEWER_MODEL_CONFIG", file);
      const server = await createServer({
        configFile: false,
        plugins: [viewerApi()],
        server: { host: "127.0.0.1", port: 0 },
      });
      await server.listen();
      const base = server.resolvedUrls!.local[0];
      try {
        const body = await fetch(`${base}api/catalog`).then((r) => r.text());
        expect(body).not.toContain(literal);
        expect(JSON.parse(body).llm).toBe(true);
        const mock = vi.fn().mockResolvedValue({ ...draftResponse(), ok: false, status: 401 });
        vi.stubGlobal("fetch", mock);
        await expect(synthesize({})).rejects.toThrow("HTTP 401");
        expect(mock.mock.calls[0][1].headers.Authorization).toBe(`Bearer ${literal}`);
        await expect(synthesize({})).rejects.not.toThrow(literal);
      } finally {
        await server.close();
        await fs.rm(dir, { recursive: true, force: true });
      }
    });
  });
});
