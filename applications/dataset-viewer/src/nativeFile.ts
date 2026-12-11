/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { NativeFileHandle } from "./NativeDatasetPicker";

export interface NativeSource {
  handle: NativeFileHandle;
  text: string;
}

export async function saveNativeFile(source: NativeSource, data: unknown) {
  const text =
    JSON.stringify(
      data,
      (_key, value) => {
        if (typeof value === "number" && !Number.isFinite(value))
          throw Error("Dataset contains a non-finite number, which JSON cannot store.");
        return value;
      },
      2,
    ) + "\n";
  if ((await (await source.handle.getFile()).text()) !== source.text)
    throw Error(
      "The dataset changed on disk. Your edits are still in the viewer; reopen the source to review the conflict.",
    );
  const writable = await source.handle.createWritable();
  try {
    await writable.write(text);
    await writable.close();
  } catch (error) {
    await writable.abort().catch(() => undefined);
    throw error;
  }
  if ((await (await source.handle.getFile()).text()) !== text)
    throw Error("The saved file does not match the dataset that was written. Check it before reusing it.");
  source.text = text;
}
