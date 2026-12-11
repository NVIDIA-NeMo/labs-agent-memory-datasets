/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { readFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import type { Plugin } from "vite";

const require = createRequire(import.meta.url);
const projectLicense = new URL("../../LICENSE", import.meta.url);
const licenseFiles = /^(?:licen[cs]es?|copying|notice|copyright(?:notice)?|third[-_ ]party)(?:[._ -]|$)/i;
const supplementalLicenses: Record<string, { file: string; source: string }[]> = {
  "hyparquet-compressors@1.1.2": [{
    file: "brotli-notices.txt",
    source: "Brotli decoder adapted from https://github.com/foliojs/brotli.js",
  }, {
    file: "fflate-MIT.txt",
    source: "gzip decoder adapted from https://github.com/101arrowz/fflate",
  }],
  "hyparquet@1.31.5": [{
    file: "snappyjs-MIT.txt",
    source: "Snappy decoder adapted from https://github.com/zhipeng-jia/snappyjs",
  }],
  "react-remove-scroll-bar@2.3.8": [{
    file: "react-remove-scroll-bar@2.3.8.txt",
    source: "The npm release declares MIT. License text: https://github.com/theKashey/react-remove-scroll-bar/blob/40feef13e0eb9df430e0e425c5664de93dc2750b/LICENSE",
  }],
  "use-composed-ref@1.4.0": [{
    file: "MIT.txt",
    source: "Upstream declares MIT in package.json and provides no separate license file or copyright notice. The SPDX MIT reference text follows.",
  }],
};

function packageDirectory(id: string): string | undefined {
  // Vite normalizes resolved paths to slash separators. Use the innermost
  // node_modules directory so nested installs retain their own versions.
  return /^\0?(.*\/node_modules\/(?:@[^/]+\/)?[^/?]+)(?:[/?]|$)/.exec(id)?.[1];
}

function packageNotice(directory: string): string {
  const { name, version, license } = JSON.parse(readFileSync(join(directory, "package.json"), "utf8"));
  const id = `${name}@${version}`;
  if (typeof license !== "string" || !license.trim()) {
    throw new Error(`Missing license identifier for bundled package ${id}`);
  }

  const files = readdirSync(directory, { withFileTypes: true })
    .filter((entry) => entry.isFile() && licenseFiles.test(entry.name))
    .map((entry) => entry.name)
    .sort();
  const supplemental = supplementalLicenses[id] ?? [];
  if (files.length === 0 && supplemental.length === 0) {
    throw new Error(`Missing license text for bundled package ${id}`);
  }

  const notice = [`${id} (${license})`];
  for (const file of files) {
    notice.push(file, readFileSync(join(directory, file), "utf8"));
  }
  for (const { file, source } of supplemental) {
    const supplementalFile = new URL(`./third-party-licenses/${file}`, import.meta.url);
    notice.push(source, readFileSync(supplementalFile, "utf8"));
  }
  return notice.join("\n\n");
}

export function distributionLicenses(): Plugin {
  return {
    name: "dataset-viewer-distribution-licenses",
    apply: "build",
    generateBundle() {
      const directories = new Set<string>();
      for (const id of this.getModuleIds()) {
        // The included module graph covers styles extracted to CSS as well as JavaScript.
        if (!this.getModuleInfo(id)?.isIncluded) continue;
        const directory = packageDirectory(id);
        if (directory) directories.add(directory);
        if (id.startsWith("\0vite/") || id === "\0commonjsHelpers.js") {
          // Vite ships browser helpers and includes the CommonJS helper attribution in its license file.
          directories.add(dirname(require.resolve("vite/package.json")));
        }
      }
      const notices = [...new Set([...directories].map(packageNotice))].sort();
      this.emitFile({ type: "asset", fileName: "LICENSE", source: readFileSync(projectLicense) });
      this.emitFile({
        type: "asset",
        fileName: "THIRD-PARTY-NOTICES.txt",
        source: ["Third-party licenses and notices for the Dataset Viewer", ...notices].join("\n\n" + "-".repeat(72) + "\n\n") + "\n",
      });
    },
  };
}
