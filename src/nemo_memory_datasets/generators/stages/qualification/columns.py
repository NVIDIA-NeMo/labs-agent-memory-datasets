# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Harbor trials in a Data Designer custom column."""

import asyncio
from pathlib import Path
from uuid import uuid4

import data_designer.config as dd

from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.generators.stages.qualification.execution import (
    qualify_candidate,
    _write_json,
)
from nemo_memory_datasets.generators.stages.qualification.schemas import CandidateReport
from nemo_memory_datasets.model_setup import ModelSetup


def qualification_column(
    *,
    domain: DomainDefinition,
    wheels: tuple[Path, ...],
    harbor_judge_setup: ModelSetup | None,
    run_path: Path,
    concurrency: int = 1,
) -> dd.CustomColumnConfig:
    """Write one structured result per input, including runtime failures."""
    if concurrency < 1:
        raise ValueError("Concurrency must be at least one.")
    stopped = asyncio.Event()
    slots = asyncio.Semaphore(concurrency)
    run_path = run_path.resolve()
    evidence = run_path / "evidence"

    @dd.custom_column_generator(
        required_columns=["input_id", "dataset_task", "tool_state", "verifier"]
    )
    async def generate(row):
        directory = evidence / f"candidate-{uuid4().hex}"
        directory.mkdir(parents=True)
        report = CandidateReport(
            input_id=row["input_id"],
            task_id=row["dataset_task"]["task_id"],
            status="not_run",
            reason="not_started",
            steps=[],
        )
        _write_json(directory / "report.json", report)
        try:
            async with slots:
                if not stopped.is_set():
                    report.status = "running"
                    report.reason = "replay_in_progress"
                    _write_json(directory / "report.json", report)
                    report = await qualify_candidate(
                        row,
                        directory,
                        domain=domain,
                        wheels=wheels,
                        harbor_judge_setup=harbor_judge_setup,
                    )
        except (Exception, asyncio.CancelledError) as exc:
            stopped.set()
            # Preserve step evidence written before the trial failed.
            report = CandidateReport.model_validate_json(
                (directory / "report.json").read_text()
            )
            report.status = "error"
            report.reason = "runtime_error"
            report.error = str(exc)
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            _write_json(directory / "report.json", report)
        row["qualification"] = {
            "score": float(report.status == "accepted"),
            "status": report.status,
            "reason": report.reason,
            "report": str((directory / "report.json").relative_to(run_path)),
        }
        return row

    return dd.CustomColumnConfig(name="qualification", generator_function=generate)
