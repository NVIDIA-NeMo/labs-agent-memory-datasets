/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import path from "node:path";
import { fileURLToPath } from "node:url";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { createHash } from "node:crypto";
import fs from "node:fs/promises";
import type { Plugin } from "vite";
import { changedRows, decode, draftSchema, problems } from "./src/model";
import { DatasetConflict, DatasetFiles } from "./datasetFiles";
import { GenerationFiles } from "./generationFiles";
import { finalDataset } from "./src/generation";

const root = fileURLToPath(new URL("../../", import.meta.url));
const exec = promisify(execFile);
export async function python(action: string, data: unknown = null) {
  const child = exec(
    process.env.VIEWER_PYTHON ?? path.join(root, ".venv/bin/python"),
    [fileURLToPath(new URL("./bridge.py", import.meta.url)), action],
    { cwd: root, maxBuffer: 32 * 1024 * 1024, timeout: 60000 },
  );
  // A bridge that dies before reading stdin raises EPIPE here; the exec rejection reports the failure.
  child.child.stdin!.on("error", () => {});
  child.child.stdin!.end(JSON.stringify(data));
  const { stdout } = await child;
  const result = JSON.parse(stdout);
  if (result.error) throw Error(result.error);
  return result;
}

const CATALOG_TTL_MS = 30_000;
const cache = new Map<string, { at: number; value: Promise<any> }>();

/**
 * Share one Python run between identical requests, including concurrent ones. Failures are never
 * cached; entries expire so edits to domain code show up without restarting the server.
 */
function memoized<T>(key: string, ttlMs: number, load: () => Promise<T>): Promise<T> {
  const hit = cache.get(key);
  if (hit && Date.now() - hit.at < ttlMs) return hit.value;
  const value = load();
  cache.set(key, { at: Date.now(), value });
  value.catch(() => cache.get(key)?.value === value && cache.delete(key));
  if (cache.size > 100) cache.delete(cache.keys().next().value!);
  return value;
}

// Everything the Python side reads from the environment, so a changed setting is never served stale.
const environmentFingerprint = () =>
  JSON.stringify(
    ["VIEWER_PYTHON", "VIEWER_DOMAIN", "VIEWER_DOMAIN_MODULE", "VIEWER_SERVER_MAP"].map(
      (k) => process.env[k],
    ),
  );

const ENV_VAR_NAME = /^[A-Z][A-Z0-9_]*$/;

/**
 * Resolve a model setup's `api_key` the way datagen does: an environment variable of that name, else the
 * plaintext value. Errors may name an environment variable but must never contain the key itself, since
 * they are returned to the browser.
 */
export function resolveApiKey(reference?: string | null): string | undefined {
  if (!reference) return undefined;
  const fromEnvironment = process.env[reference];
  if (fromEnvironment) return fromEnvironment;
  if (ENV_VAR_NAME.test(reference))
    throw Error(`Set ${reference} in the server environment (required by VIEWER_MODEL_CONFIG).`);
  return reference;
}

async function modelConfig(file: string) {
  // Keyed by content so editing the YAML takes effect immediately; an unreadable file is left to Python to report.
  const text = await fs.readFile(file, "utf8").catch(() => null);
  if (text === null) return python("model-config", file);
  const key = `model-config:${environmentFingerprint()}:${createHash("sha256").update(file).update(text).digest("hex")}`;
  return memoized(key, Infinity, () => python("model-config", file));
}

async function draftProvider(): Promise<{
  base: string;
  model: string;
  apiKey?: string;
  headers: Record<string, string>;
  timeout_ms: number;
  parameters: Record<string, unknown>;
}> {
  if (process.env.VIEWER_MODEL_CONFIG) {
    const config = await modelConfig(path.resolve(root, process.env.VIEWER_MODEL_CONFIG));
    return { ...config, apiKey: resolveApiKey(config.api_key_env) };
  }
  const base = process.env.VIEWER_LLM_BASE_URL;
  const model = process.env.VIEWER_LLM_MODEL;
  if (!base || !model)
    throw Error(
      "Set VIEWER_MODEL_CONFIG to a model-setup YAML file and restart the server to enable drafting.",
    );
  return {
    base,
    model,
    apiKey: process.env.VIEWER_LLM_API_KEY ?? process.env.NGC_INFERENCE_API_KEY,
    headers: {},
    timeout_ms: 90000,
    parameters: {},
  };
}

export async function synthesize(data: unknown) {
  const { base, model, apiKey, headers, timeout_ms, parameters } = await draftProvider();
  const response = await fetch(`${base.replace(/\/$/, "")}/chat/completions`, {
    method: "POST",
    signal: AbortSignal.timeout(timeout_ms),
    headers: {
      "Content-Type": "application/json",
      ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      ...headers,
    },
    body: JSON.stringify({
      ...parameters,
      model,
      response_format: { type: "json_object" },
      messages: [
        {
          role: "system",
          content:
            "Draft one additional memory task step from the supplied instruction, preceding task context, selected facts, and tool inventory. Return ONLY valid json with name, instruction, summary, key_details (string array), checks (at least two). Each check must use type agent_response_includes, check_id (alphanumeric/underscore/hyphen, <=64 chars), description, key_detail, and category (current_instructions for requirements in the current request, or memory_application for facts or lessons recalled from earlier steps). Checks must verify concrete distinct outcomes. Preserve the requested intent. Do not leak selected memory facts into the user instruction; they should be recalled. Do not invent tool state, IDs, SQL, or oracle calls. This is a proposal reviewed by the user.",
        },
        { role: "user", content: `Draft the step as json using this context:\n${JSON.stringify(data)}` },
      ],
    }),
  });
  if (!response.ok) throw Error(`Draft provider returned HTTP ${response.status}.`);
  const result = await response.json();
  return draftSchema.parse(JSON.parse(result.choices?.[0]?.message?.content ?? "null"));
}

function draftingCapability() {
  return draftProvider().then(
    () => ({ llm: true }),
    (error: Error) => ({ llm: false, llm_error: error.message }),
  );
}

async function catalog(data: unknown = null) {
  const [tools, drafting] = await Promise.all([
    memoized(`catalog:${environmentFingerprint()}:${JSON.stringify(data)}`, CATALOG_TTL_MS, () =>
      python("catalog", data),
    ),
    draftingCapability(),
  ]);
  return { ...tools, ...drafting };
}

export function viewerApi(workspaceRoot = root): Plugin {
  const files = new DatasetFiles(
    workspaceRoot,
    process.env.DATASET_PATH ? path.resolve(process.env.DATASET_PATH) : undefined,
  );
  const generations = new GenerationFiles(workspaceRoot);
  async function openSource(requested: string, expected?: unknown, trusted = false) {
    const source = await generations.open(requested, trusted);
    if (!source.generationOnly && source.sourcePath.endsWith(".json") && finalDataset(source.data)) {
      const editable = await files.open(source.sourcePath, expected, trusted);
      return { ...editable, generation: source.generation, readOnly: false };
    }
    if (expected !== undefined) throw Error("Choose the original editable JSON dataset before saving.");
    return { ...source, mounted: true, revision: "", sourceId: "", reformats: false, readOnly: true };
  }
  return {
    name: "dataset-viewer-api",
    configureServer(server) {
      server.middlewares.use("/api", async (req, res) => {
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Cache-Control", "no-store");
        try {
          if (req.headers.origin && req.headers.origin !== `http://${req.headers.host}`)
            throw Error("Request origin does not match the viewer.");
          const route = req.url?.split("?")[0];
          let result: unknown;
          if (req.method === "GET" && route === "/capabilities") {
            result = await draftingCapability();
          } else if (req.method === "GET" && route === "/dataset") {
            result = process.env.DATASET_PATH ? await openSource(path.resolve(process.env.DATASET_PATH), undefined, true) : { mounted: false };
          } else if (req.method === "GET" && route === "/datasets") {
            result = await files.list();
          } else if (req.method === "GET" && route === "/catalog") {
            result = await catalog();
          } else if (req.method === "POST") {
            if (!req.headers["content-type"]?.startsWith("application/json"))
              throw Error("Expected application/json.");
            const chunks: Buffer[] = [];
            let size = 0;
            for await (const chunk of req) {
              size += chunk.length;
              if (size > 32 * 1024 * 1024) throw Error("Request exceeds 32 MB.");
              chunks.push(chunk);
            }
            const body = JSON.parse(Buffer.concat(chunks).toString());
            if (route === "/catalog") result = await catalog(body);
            else if (route === "/open") {
              if (typeof body.path !== "string" || !body.path.trim())
                throw Error("Choose an existing dataset path.");
              result = await openSource(body.path, body.expected);
            } else if (route === "/artifact") {
              result = await generations.artifact(body.id, body.path);
            } else if (route === "/draft") result = await synthesize(body);
            else if (route === "/validate" || route === "/save") {
              const rows = decode(body.data);
              if (route === "/save" && typeof body.sourceId !== "string")
                throw Error("Choose the existing dataset file before saving.");
              // Saving only enforces viewer rules on tasks the user changed, so a dataset that
              // already deviated from them stays savable. Native-save preflight requests
              // contain only the edited rows; server saves derive their scope from the source.
              const scope =
                route === "/save"
                  ? changedRows(rows, await files.rows(body.sourceId, body.revision))
                  : rows.map((_, i) => i);
              const errors = scope.flatMap((i) => problems(rows[i]).map((e) => `Task ${i + 1}: ${e}`));
              if (errors.length) throw Error(errors.join("\n"));
              result = await python("validate", rows);
              if (route === "/save") result = await files.save(body.sourceId, body.revision, body.data);
            } else {
              res.statusCode = 404;
              throw Error("Unknown viewer endpoint.");
            }
          } else {
            res.statusCode = 404;
            throw Error("Unknown viewer endpoint.");
          }
          res.end(JSON.stringify(result));
        } catch (error) {
          if (res.statusCode === 200) res.statusCode = error instanceof DatasetConflict ? 409 : 400;
          res.end(JSON.stringify({ error: error instanceof Error ? error.message : String(error) }));
        }
      });
    },
  };
}
