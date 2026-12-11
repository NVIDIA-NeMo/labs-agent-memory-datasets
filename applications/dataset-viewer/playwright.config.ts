/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { defineConfig } from "@playwright/test";
import { fileURLToPath } from "node:url";

export default defineConfig({
  testDir: "./e2e",
  testIgnore: "**/static.spec.ts",
  use: { baseURL: "http://127.0.0.1:5198", viewport: { width: 1600, height: 1000 } },
  webServer: {
    command: "npm run dev -- --port 5198 --strictPort",
    url: "http://127.0.0.1:5198",
    reuseExistingServer: !process.env.CI,
    env: {
      VIEWER_DOMAIN: "",
      VIEWER_DOMAIN_MODULE: "tests.viewer_fixture:DOMAIN_REGISTRY",
      VIEWER_SERVER_MAP: "",
      PYTHONPATH: fileURLToPath(new URL("../../", import.meta.url)),
    },
  },
  reporter: "list",
});
