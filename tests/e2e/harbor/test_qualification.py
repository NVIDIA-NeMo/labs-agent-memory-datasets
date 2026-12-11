# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check qualification with greenhouse state and packaged solutions."""

from copy import deepcopy
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from data_designer.config.utils.storage_encoding import encode_storage_table
from data_designer.config.utils.storage_schema import JsonStoragePlan


@pytest.mark.skipif(
    not os.environ.get("NEMO_QUALIFICATION_WHEEL"),
    reason="Set NEMO_QUALIFICATION_WHEEL to run Docker trials.",
)
def test_harbor_qualification_accepts_valid_and_rejects_failed_cases(
    candidate, tmp_path
):
    wheel = Path(os.environ["NEMO_QUALIFICATION_WHEEL"])
    rows = [candidate]
    for reason in ("tool_error", "failed_check"):
        row = deepcopy(candidate)
        row["input_id"] = reason
        first = row["verifier"]["steps"][0]
        if reason == "tool_error":
            first["oracle"]["calls"][0]["tool"] = "unknown_tool"
        else:
            first["checks"][0]["query"] = "SELECT COUNT(*)=0 FROM plants"
        rows.append(row)
    source = tmp_path / "parquet-files"
    source.mkdir()
    # Preserve object-valued columns in the generation pipeline's format.
    input_path = source / "input.parquet"
    pq.write_table(
        encode_storage_table(
            pd.DataFrame(rows),
            JsonStoragePlan(
                columns={
                    name: [[]] for name in ("dataset_task", "tool_state", "verifier")
                }
            ),
        ),
        input_path,
    )
    original = input_path.read_bytes()
    from nemo_memory_datasets.cli import app
    from typer.testing import CliRunner

    result = CliRunner().invoke(
        app,
        [
            "qualify",
            str(source),
            "--output-dir",
            str(tmp_path / "run"),
            "--domain",
            "alien-greenhouse",
            "--wheel",
            str(wheel),
            "--concurrency",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert pq.read_table(tmp_path / "run/dataset").num_rows == 1
    rejected = pq.read_table(
        next((tmp_path / "run").glob("stage-*/filter/rejected.parquet"))
    ).to_pylist()
    assert {row["qualification"]["reason"] for row in rejected} == {
        "tool_error",
        "failed_check",
    }
    reports = [
        json.loads(path.read_text())
        for path in (tmp_path / "run/evidence").glob("*/report.json")
    ]
    valid = next(report for report in reports if report["status"] == "accepted")
    assert [step["status"] for step in valid["steps"]] == ["accepted"] * 3
    assert valid["steps"][1]["checks"][0]["initial"] is False
    for report in reports:
        if report["status"] == "rejected":
            assert [step["status"] for step in report["steps"]] == [
                "rejected",
                "not_run",
                "not_run",
            ]
    assert input_path.read_bytes() == original
    for instruction in (tmp_path / "run/evidence").rglob("instruction.md"):
        assert "Private" not in instruction.read_text()
