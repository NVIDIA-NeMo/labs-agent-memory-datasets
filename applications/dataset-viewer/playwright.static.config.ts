/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "static.spec.ts",
  use: {
    baseURL: "http://127.0.0.1:5199/dataset-viewer/",
    viewport: { width: 1600, height: 1000 },
  },
  webServer: {
    command: "npm run build && npx vite preview --host 127.0.0.1 --port 5199 --strictPort --base /dataset-viewer/",
    url: "http://127.0.0.1:5199/dataset-viewer/",
    env: { VITE_BASE_PATH: "./" },
  },
  reporter: "list",
});
