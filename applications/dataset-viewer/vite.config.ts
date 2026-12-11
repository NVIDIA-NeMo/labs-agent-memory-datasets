/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import { distributionLicenses } from "./distributionLicenses";
import { viewerApi } from "./server";

export default defineConfig({
  base: process.env.VITE_BASE_PATH || "/",
  plugins: [react(), viewerApi(), distributionLicenses()],
  server: { watch: { usePolling: true, interval: 200 } },
  test: { include: ["src/**/*.test.ts", "server.test.ts", "datasetFiles.test.ts", "generationFiles.test.ts"] },
});
