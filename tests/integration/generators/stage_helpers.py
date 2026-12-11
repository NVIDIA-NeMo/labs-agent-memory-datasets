# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test helpers for running stage columns and checking their output."""

import asyncio
from inspect import isawaitable

from mcp.types import Tool

from tests.state_stores import NotesServer


def run_column(column, row, models):
    result = column.generator_function(
        row,
        column.generator_params,
        models=models,
    )
    return asyncio.run(result) if isawaitable(result) else result


def assert_notes_tools(tools):
    assert set(tools) == {"notes"}
    assert [Tool.model_validate(tool) for tool in tools["notes"]] == (
        NotesServer.list_tool_specs()
    )


def passing_scores(column):
    return {
        score.name: {
            "score": 1,
            "reasoning": "Meets the criterion.",
        }
        for score in column.generator_params.judges[0].column.scores
    }
