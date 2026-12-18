/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import type { Inspection } from "./generation";
import { loadCombinedRunEntries } from "./useRunEntries";

function makeInspection(data: unknown, artifacts: { path: string; kind: "rows" | "metadata" }[]): Inspection {
  return {
    data,
    generation: {
      id: "run-1",
      label: "Run 1",
      artifacts,
      metadata: {},
      warnings: [],
    },
  };
}

describe("loadCombinedRunEntries", () => {
  it("preserves initial dataset rows and other rejection batches when one artifact fails", async () => {
    const inspection = makeInspection(
      [
        {
          dataset_task: {
            task_id: "task_1",
            title: "Accepted task",
            description: "Check inbox.",
            stressors: [],
            steps: [
              {
                step_id: "step_1",
                name: "Check inbox",
                workload: { workload_id: "w_1", user_turns: ["Check my inbox."] },
              },
            ],
          },
          blueprint: {
            title: "Accepted task",
            description: "Check inbox.",
            stressors: [],
            dependencies: [],
            step_briefs: [
              { summary: "Check inbox", key_details: [], write_dependency_ids: [], read_dependency_ids: [] },
            ],
          },
          tool_state: {},
          verifier: { steps: [] },
        },
      ],
      [
        { path: "stage-artifacts/stage-01-scenario/filter/rejected.parquet", kind: "rows" },
        { path: "stage-artifacts/stage-02-blueprint/filter/rejected.parquet", kind: "rows" },
      ],
    );

    const result = await loadCombinedRunEntries(inspection, async (path) => {
      if (path.includes("stage-01")) {
        throw new Error("corrupt parquet");
      }
      return {
        kind: "rows",
        data: [{ dataset_task: { task_title: "Discarded at stage 2", steps: [] } }],
      };
    });

    expect(result.entries).toHaveLength(2);
    expect(result.entries[0]?.outcome).toBe("successful");
    expect(result.entries[1]?.outcome).toBe("rejected");
    expect(result.entries[1]?.stage).toBe("blueprint");
    expect(result.error).toContain("stage-01-scenario");
    expect(result.error).toContain("corrupt parquet");
  });
});
