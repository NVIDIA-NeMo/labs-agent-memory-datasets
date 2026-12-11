# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RewardKit criteria for final state exposed by registered MCP servers."""

import json
from pathlib import Path
from rewardkit import criteria, criterion
from nemo_memory_datasets.tool_servers.sql import evaluate_query


@criterion(description="{check_description}", shared=True)
def tool_state(
    workspace: Path,  # Required by RewardKit; checks read the MCP database directly.
    state_path: str,
    query: str,
    check_description: str,
) -> bool:
    path = Path(state_path)
    return evaluate_query(path, query, before=path.with_name("before.sqlite"))


def register_tool_state_checks() -> None:
    # The adapter validates checks.json against CheckSuite before writing this file.
    suite_path = Path(__file__).parent.parent / "checks.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    state_paths = {
        state_file["server"]: state_file["path"] for state_file in suite["state_files"]
    }
    for check in suite["checks"]:
        if (
            check["type"] == "tool_state"
            and check["category"] == "current_instructions"
        ):
            criteria.tool_state(
                state_path=state_paths[check["server"]],
                query=check["query"],
                check_description=check["description"],
                name=check["check_id"],
                weight=check["weight"],
            )


register_tool_state_checks()
