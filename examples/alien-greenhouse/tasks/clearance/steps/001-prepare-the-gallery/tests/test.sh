#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if compgen -G "/tests/*/agent_response.toml" > /dev/null || [[ -f /tests/memory_probes/memory_probes.toml ]]; then
  : "${REWARDKIT_JUDGE:?Set REWARDKIT_JUDGE to the RewardKit judge for semantic checks}"

  if python -c 'import os; from rewardkit.agents import known_agents; raise SystemExit(os.environ["REWARDKIT_JUDGE"] not in known_agents())'; then
    echo "Generated semantic checks require a direct LLM judge; agent backends are not supported" >&2
    exit 1
  fi

  if [[ ! -s /logs/agent/trajectory.json ]]; then
    echo "Semantic checks require a non-empty /logs/agent/trajectory.json" >&2
    exit 1
  fi
fi

rewardkit /tests
