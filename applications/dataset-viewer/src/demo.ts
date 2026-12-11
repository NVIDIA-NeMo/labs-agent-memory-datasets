/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { synchronize, type Row } from "./model";

export function demo(): Row[] {
  const names = [
    "Establish the release decision",
    "Prepare the rollout",
    "Write the customer update",
    "Review the launch",
  ];
  const instructions = [
    "We agreed that Project Atlas ships on Thursday with Maya as the launch owner. Record the decision and explain the plan.",
    "Prepare the rollout plan using the owner and timing we agreed on. Establish that we will use a 10% canary before the full rollout.",
    "Write the customer announcement using the launch timing we agreed on. Keep it concise.",
    "Review the launch readiness with the owner and use the rollout approach we settled on. Explain any remaining work.",
  ];
  const row: Row = {
    dataset_task: {
      task_id: "example-atlas",
      title: "The Atlas launch",
      description: "A release decision flows into planning, communication, and review.",
      stressors: ["continuity_recall"],
      steps: names.map((name, i) => ({
        step_id: `step-${i + 1}`,
        name,
        workload: { workload_id: `workload-${i + 1}`, user_turns: [instructions[i]] },
      })),
    },
    blueprint: {
      title: "The Atlas launch",
      description: "A release decision flows through four sessions.",
      stressors: ["continuity_recall"],
      step_briefs: names.map((summary) => ({
        summary,
        key_details: [],
        write_dependency_ids: [],
        read_dependency_ids: [],
      })),
      dependencies: [
        {
          dependency_id: "dep-timing",
          fact: "Project Atlas will launch on Thursday.",
          written_in_step_index: 1,
          read_in_step_indices: [2, 3],
        },
        {
          dependency_id: "dep-owner",
          fact: "Maya is the Atlas launch owner.",
          written_in_step_index: 1,
          read_in_step_indices: [2, 4],
        },
        {
          dependency_id: "dep-canary",
          fact: "Use a 10% canary before the full Atlas rollout.",
          written_in_step_index: 2,
          read_in_step_indices: [4],
        },
      ],
    },
    verifier: {
      steps: names.map((_, i) => ({
        step_id: `step-${i + 1}`,
        memory_probes: [],
        oracle: null,
        checks: [
          {
            check_id: "outcome",
            type: "agent_response_includes",
            category: "current_instructions",
            description: "Response completes the requested launch work.",
            key_detail: instructions[i],
          },
          {
            check_id: "decision",
            type: "agent_response_includes",
            category: i === 0 ? "current_instructions" : "memory_application",
            description: "Response reflects the applicable launch decisions.",
            key_detail:
              i === 3
                ? "Maya owns the launch and rollout starts with a 10% canary."
                : i === 2
                  ? "Atlas launches on Thursday."
                  : "Thursday launch with Maya as owner.",
          },
        ],
      })),
    },
  };
  synchronize(row);
  return [row];
}
