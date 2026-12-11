/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, it, vi } from "vitest";
import type { NativeFileHandle } from "./NativeDatasetPicker";
import { saveNativeFile } from "./nativeFile";

function setup() {
  let disk = '{"title":"Original"}';
  let pending = "";
  const writer = {
    write: vi.fn(async (text: string) => {
      pending = text;
    }),
    close: vi.fn(async () => {
      disk = pending;
    }),
    abort: vi.fn(async () => {}),
  };
  const handle = {
    getFile: async () => new File([disk], "dataset.json"),
    createWritable: vi.fn(async () => writer),
  } as unknown as NativeFileHandle;
  return {
    source: { handle, text: disk },
    writer,
    read: () => disk,
    replace: (text: string) => {
      disk = text;
    },
  };
}

it("saves and verifies native JSON, preserving false, null, and envelope metadata across repeated saves", async () => {
  const { source, read } = setup();
  const data = { rows: [{ active: false, value: null }], metadata: { kept: true } };
  await saveNativeFile(source, data);
  expect(JSON.parse(read())).toEqual(data);
  expect(source.text).toBe(read());
  await saveNativeFile(source, { ...data, title: "Second edit" });
  expect(JSON.parse(read()).title).toBe("Second edit");
});

it("preserves external changes and refuses non-finite values before writing", async () => {
  const { source, replace, read } = setup();
  replace('{"external":true}');
  await expect(saveNativeFile(source, {})).rejects.toThrow("changed on disk");
  expect(read()).toBe('{"external":true}');
  const other = setup();
  await expect(saveNativeFile(other.source, { value: Infinity })).rejects.toThrow("non-finite");
  expect(other.source.handle.createWritable).not.toHaveBeenCalled();
});

it.each(["write", "close"] as const)("keeps the file and snapshot after %s fails", async (operation) => {
  const { source, writer, read } = setup();
  const original = source.text;
  writer[operation].mockRejectedValueOnce(Error("Disk full"));
  await expect(saveNativeFile(source, {})).rejects.toThrow("Disk full");
  expect(writer.abort).toHaveBeenCalled();
  expect(source.text).toBe(original);
  expect(read()).toBe(original);
});

it("reports incorrect saved content and keeps the original snapshot", async () => {
  const { source, writer, replace, read } = setup();
  const original = source.text;
  writer.close.mockImplementationOnce(async () => {
    replace('{"truncated":true}');
  });
  await expect(saveNativeFile(source, { title: "Edited" })).rejects.toThrow("saved file does not match");
  expect(read()).toBe('{"truncated":true}');
  expect(source.text).toBe(original);
});

it("keeps the file and snapshot when write permission is denied", async () => {
  const { source, read } = setup();
  const original = source.text;
  vi.mocked(source.handle.createWritable).mockRejectedValueOnce(
    new DOMException("Permission denied", "NotAllowedError"),
  );
  await expect(saveNativeFile(source, {})).rejects.toThrow("Permission denied");
  expect(read()).toBe(original);
  expect(source.text).toBe(original);
});
