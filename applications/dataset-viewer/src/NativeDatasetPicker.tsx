/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useRef, useState } from "react";
import { Alert, Button, Code, Group, Menu, Modal, Stack, Text, Title } from "@mantine/core";

export type NativeFileHandle = FileSystemFileHandle & {
  requestPermission?: (options: { mode: "readwrite" }) => Promise<PermissionState>;
};
type PickerWindow = Window & {
  showOpenFilePicker?: (options: {
    multiple: boolean;
    types: { description: string; accept: Record<string, string[]> }[];
  }) => Promise<NativeFileHandle[]>;
};

export async function pickNativeFile(jsonOnly = false): Promise<NativeFileHandle | undefined> {
  const picker = (window as PickerWindow).showOpenFilePicker;
  if (!picker) return undefined;
  const [handle] = await picker.call(window, {
    multiple: false,
    types: [
      {
        description: "Dataset",
        accept: {
          "application/json": [".json"],
          ...(!jsonOnly ? { "application/octet-stream": [".parquet"] } : {}),
        },
      },
    ],
  });
  return handle;
}

export function NativeDatasetPicker({
  disabled,
  onFile,
  onFolder,
  onError,
}: {
  disabled: boolean;
  onFile: (file: File, handle?: NativeFileHandle) => void;
  onFolder: (files: File[]) => void;
  onError: (error: unknown) => void;
}) {
  const fileInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  function openFolder() {
    setHelpOpen(false);
    folderInput.current?.click();
  }
  async function openFile() {
    setHelpOpen(false);
    try {
      const handle = await pickNativeFile();
      if (handle) onFile(await handle.getFile(), handle);
      else fileInput.current?.click();
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) onError(error);
    }
  }
  return (
    <>
      <input
        ref={fileInput}
        type="file"
        accept=".json,.parquet,application/json"
        hidden
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          if (file) onFile(file);
          event.currentTarget.value = "";
        }}
      />
      <input
        type="file"
        multiple
        hidden
        ref={(input) => {
          folderInput.current = input;
          if (input) input.webkitdirectory = true;
        }}
        onChange={(event) => {
          const files = Array.from(event.currentTarget.files ?? []);
          if (files.length) onFolder(files);
          event.currentTarget.value = "";
        }}
      />
      <Menu>
        <Menu.Target>
          <Button size="xs" variant="default" disabled={disabled}>
            Open dataset
          </Button>
        </Menu.Target>
        <Menu.Dropdown>
          <Menu.Item onClick={() => void openFile()}>Open file…</Menu.Item>
          <Menu.Item onClick={openFolder}>Open run folder…</Menu.Item>
          <Menu.Divider />
          <Menu.Item onClick={() => setHelpOpen(true)}>Which dataset should I open?</Menu.Item>
        </Menu.Dropdown>
      </Menu>
      <Modal
        opened={helpOpen}
        onClose={() => setHelpOpen(false)}
        title="Which dataset should I open?"
        size="lg"
      >
        <Stack gap="lg">
          <Alert color="teal" title="For stages, yields, and rejected candidates, open the run folder">
            Choose <strong>Open run folder…</strong> and select the generation run directory, for example{" "}
            <Code>artifacts/first-run</Code>. This loads its dataset, recorded metrics,
            and stage artifacts together.
          </Alert>
          <div>
            <Title order={5}>Open one dataset file</Title>
            <Text size="sm">
              Choose <strong>Open file…</strong> and select one of these files inside your run:
            </Text>
            <Stack gap="xs" mt="sm">
              <Text size="sm">
                <Code>dataset/output.json</Code> — the final JSON dataset.
              </Text>
              <Text size="sm">
                <Code>dataset/batch_00000.parquet</Code> — one batch of the final Parquet dataset.
              </Text>
            </Stack>
            <Text size="sm" mt="sm">
              If there are several Parquet batches, open the run folder to load them together.
            </Text>
          </div>
          <div>
            <Title order={5}>Inspect one intermediate or rejected batch</Title>
            <Text size="sm">
              Use <strong>Open file…</strong> for a specific stage file, for example{" "}
              <Code>stage-3-task-generation/filter/rejected.parquet</Code>. Partial and rejected rows open
              in the Generation view.
            </Text>
          </div>
          <Text size="sm" c="dimmed">
            Opening one file shows its rows. Opening its run folder also includes the surrounding stages and
            yield metrics.
          </Text>
          <Group justify="flex-end">
            <Button variant="subtle" onClick={() => setHelpOpen(false)}>
              Got it
            </Button>
            <Button variant="default" disabled={disabled} onClick={() => void openFile()}>
              Open file…
            </Button>
            <Button disabled={disabled} onClick={openFolder}>
              Open run folder…
            </Button>
          </Group>
        </Stack>
      </Modal>
    </>
  );
}
