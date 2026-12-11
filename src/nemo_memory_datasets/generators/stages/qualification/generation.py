# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and filter the qualification stage."""

import hashlib
import json
from pathlib import Path

import data_designer.config as dd
import pyarrow.parquet as pq

from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.generators.filtering import apply_stage_filter
from nemo_memory_datasets.generators.stages.base import Stage, StageFilterCriterion
from nemo_memory_datasets.generators.stages.qualification.columns import (
    qualification_column,
)
from nemo_memory_datasets.harbor.adapter import (
    _load_wheels,
    _normalize_distribution_name,
)
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.tool_servers import WheelBuild

QUALIFICATION_STAGE_NAME = "qualification"
QUALIFICATION_CRITERIA = (
    StageFilterCriterion(
        name="oracle_replay",
        path="qualification.score",
        min_score=1.0,
        explanation_path="qualification.reason",
    ),
)


def qualification_version(
    domain: DomainDefinition,
    wheels: tuple[Path, ...],
    harbor_judge_setup: ModelSetup | None,
) -> str:
    """Check wheels and identify the runtime settings used by this run."""
    artifacts = _load_wheels(wheels)
    required = {"nemo-memory-datasets"} | {
        _normalize_distribution_name(server.runtime.distribution)
        for server in domain.mcp_servers
        if isinstance(server.runtime, WheelBuild)
    }
    if missing := required - artifacts.keys():
        raise ValueError(
            f"Qualification requires --wheel for: {', '.join(sorted(missing))}."
        )
    return json.dumps(
        {
            "version": 6,
            "domain": domain.name,
            "wheels": {
                str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in wheels
            },
            "harbor_judge": hashlib.sha256(
                harbor_judge_setup.model_dump_json().encode()
            ).hexdigest()
            if harbor_judge_setup
            else None,
            "servers": [
                {
                    "name": server.name,
                    "port": server.port,
                    "module": server.server.__module__,
                    "runtime": server.runtime.model_dump(mode="json"),
                }
                for server in domain.mcp_servers
            ],
        },
        sort_keys=True,
    )


def build_qualification_stage(
    *,
    domain: DomainDefinition,
    wheels: tuple[Path, ...],
    harbor_judge_setup: ModelSetup | None,
    run_path: Path,
    concurrency: int = 1,
) -> Stage:
    """Build the stage that records and filters qualification results."""
    builder = dd.DataDesignerConfigBuilder()
    builder.add_column(
        qualification_column(
            domain=domain,
            wheels=wheels,
            harbor_judge_setup=harbor_judge_setup,
            run_path=run_path,
            concurrency=concurrency,
        )
    )
    return Stage(
        name=QUALIFICATION_STAGE_NAME,
        builder=builder,
        filter_criteria=QUALIFICATION_CRITERIA,
    )


def complete_qualification(stage_path: Path, expected_ids: list[str]) -> Path:
    """Require complete execution before applying the candidate acceptance filter."""
    dataset = pq.ParquetDataset(stage_path / "parquet-files")
    actual_ids = dataset.read(columns=["input_id"])["input_id"].to_pylist()
    if len(actual_ids) != len(expected_ids) or set(actual_ids) != set(expected_ids):
        raise RuntimeError(
            "Qualification lost or repeated input records. Inspect the run evidence."
        )
    results = dataset.read(columns=["qualification"])["qualification"].to_pylist()
    if any(result["status"] not in {"accepted", "rejected"} for result in results):
        raise RuntimeError(
            "Qualification could not complete. Inspect the run evidence."
        )
    return apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name=QUALIFICATION_STAGE_NAME,
        criteria=QUALIFICATION_CRITERIA,
    )
