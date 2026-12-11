/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Page } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";

let handleId = 0;
/** Supply an OS-file handle for browser automation; real users choose it in the native dialog. */
export async function linkNativeSave(page: Page, target: string) {
  const id = handleId++;
  const read = `readNativeDataset${id}`;
  const write = `writeNativeDataset${id}`;
  await page.exposeFunction(read, () => fs.readFile(target, "utf8"));
  await page.exposeFunction(write, (text: string) => fs.writeFile(target, text));
  await page.evaluate(
    ({ read, write, name }) => {
      const bridge = window as unknown as Record<string, (...args: string[]) => Promise<string>>;
      const handle = {
        name,
        kind: "file",
        getFile: async () => new File([await bridge[read]()], name, { type: "application/json" }),
        createWritable: async () => {
          let pending: string | undefined;
          return {
            write: async (text: string) => {
              pending = text;
            },
            close: async () => {
              if (pending !== undefined) await bridge[write](pending);
              pending = undefined;
            },
            abort: async () => {
              pending = undefined;
            },
          };
        },
      };
      Object.defineProperty(window, "showOpenFilePicker", {
        configurable: true,
        value: async () => [handle],
      });
    },
    { read, write, name: path.basename(target) },
  );
}

export async function selectNativeDataset(page: Page, target: string) {
  if ((await fs.stat(target)).isDirectory()) {
    const choosing = page.waitForEvent("filechooser");
    await page.getByRole("menuitem", { name: "Open run folder…", exact: true }).click();
    await (await choosing).setFiles(target);
  } else {
    await linkNativeSave(page, target);
    await page.getByRole("menuitem", { name: "Open file…", exact: true }).click();
  }
}
