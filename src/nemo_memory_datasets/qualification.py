# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify an existing dataset through a standalone Data Designer workflow."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import data_designer.config as dd
from data_designer.config.utils.io_helpers import read_parquet_dataset
from data_designer.config.utils.storage_encoding import create_logical_dataframe
from data_designer.config.utils.storage_schema import (
    JSON_STORAGE_RUN_KEY,
    JsonStoragePlan,
)
from data_designer.errors import DataDesignerError
from data_designer.interface import DataDesigner, ResumeMode, WorkflowMetadata
from dotenv import load_dotenv
from pydantic import ValidationError
from nemo_memory_datasets.generators.stages.verifier.schemas import Verifier
from nemo_memory_datasets.generators.stages.verifier.checks import (
    AgentResponseIncludesCheck,
)
import typer

from nemo_memory_datasets.domains import (
    DomainDefinition,
    get_domain,
    load_domain_module,
)
from nemo_memory_datasets.generators.run_artifacts import (
    DatasetFormat,
    package_run,
    write_metrics,
)
from nemo_memory_datasets.generators.stages.qualification import (
    build_qualification_stage,
    complete_qualification,
    qualification_version,
)
from nemo_memory_datasets.harbor.adapter import AdapterError, _validate_output_root
from nemo_memory_datasets.generators.stages.qualification.execution import (
    _write_json,
    judge_environment,
)
from nemo_memory_datasets.model_setup import ModelSetup, load_model_setup


def _read_input(input_path: Path) -> tuple[list[Path], list[dict]]:
    json_path = input_path / "output.json"
    parquet_files = sorted(input_path.glob("*.parquet"))
    if json_path.is_file() and not parquet_files:
        files, rows = [json_path], json.loads(json_path.read_text())
    elif parquet_files and not json_path.exists():
        files, rows = (
            parquet_files,
            read_parquet_dataset(input_path).to_dict(orient="records"),
        )
    else:
        raise ValueError(
            "Input must contain output.json or Parquet files, but not both."
        )
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input must contain at least one candidate.")
    for row in rows:
        if (
            not isinstance(row, dict)
            or not {"input_id", "dataset_task", "tool_state", "verifier"} <= row.keys()
            or not isinstance(row["dataset_task"], dict)
            or not row["dataset_task"].get("task_id")
        ):
            raise ValueError(
                "Each candidate requires input_id, dataset_task with task_id, tool_state, and verifier."
            )
    ids = [row["input_id"] for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(
        set(ids)
    ) != len(ids):
        raise ValueError("Candidates must have unique, nonempty input_id values.")
    return files, rows


def _qualification_seed_source(rows: list[dict]) -> dd.DataFrameSeedSource:
    # Store task inputs and intermediate verifier data as JSON to preserve
    # heterogeneous values and omitted object keys.
    columns = [
        "dataset_task",
        "tool_state",
        "verifier_checks",
        "verifier_oracles",
        "verifier",
    ]
    frame = create_logical_dataframe(rows, columns)
    frame.attrs[JSON_STORAGE_RUN_KEY] = JsonStoragePlan(
        columns={name: [[]] for name in columns if name in frame.columns}
    ).model_dump()
    return dd.DataFrameSeedSource(df=frame)


def _check_runtime(rows: list[dict], harbor_judge_setup: ModelSetup | None) -> None:
    for row in rows:
        try:
            verifier = Verifier.model_validate(row["verifier"])
        except ValidationError:
            continue
        if any(
            isinstance(check, AgentResponseIncludesCheck)
            for step in verifier.steps
            for check in step.checks
        ):
            judge_environment(harbor_judge_setup)
            break
    try:
        subprocess.run(["docker", "info"], check=True, capture_output=True, timeout=30)
        subprocess.run(
            ["docker", "compose", "version"],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            "Qualification requires a running Docker service and Docker Compose."
        ) from exc


def qualify_dataset(
    input_path: Path,
    output_path: Path,
    *,
    domain: DomainDefinition,
    wheels: tuple[Path, ...],
    harbor_judge_setup: ModelSetup | None = None,
    concurrency: int = 1,
    overwrite: bool = False,
) -> Path:
    """Return the accepted dataset path. Preserve candidate failures and runtime evidence."""
    if concurrency < 1 or not domain.mcp_servers:
        raise ValueError(
            "Qualification requires MCP servers and a positive concurrency limit."
        )
    if output_path.is_symlink():
        raise ValueError("The output directory must not be a symbolic link.")
    input_path, output_path = input_path.resolve(), output_path.resolve()
    _validate_output_root(output_path, input_path, wheels)
    if output_path.is_relative_to(input_path):
        raise ValueError("The output directory must be outside the input directory.")
    files, rows = _read_input(input_path)
    version = {
        "inputs": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
        },
        "runtime": json.loads(
            qualification_version(domain, wheels, harbor_judge_setup)
        ),
        "concurrency": concurrency,
    }
    manifest = output_path / "qualification-run.json"
    reuse = False
    if output_path.exists():
        if not manifest.is_file():
            raise ValueError(
                "Output already exists and is not a qualification run. Choose another directory."
            )
        if not overwrite:
            if json.loads(manifest.read_text()) != version:
                raise ValueError(
                    "Inputs or settings changed. Use --overwrite or a new output directory."
                )
            metadata_path = output_path / "workflow-metadata.json"
            metadata = (
                json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
            )
            stages = metadata.get("stages", [])
            if len(stages) != 1 or stages[0]["status"] not in {
                "completed",
                "completed_empty",
            }:
                raise ValueError(
                    "The previous run did not complete. Use --overwrite to rerun qualification."
                )
            reuse = True
    if not reuse:
        _check_runtime(rows, harbor_judge_setup)
        if output_path.exists():
            shutil.rmtree(output_path)
        output_path.mkdir(parents=True)
        snapshot = output_path / "input"
        snapshot.mkdir()
        for path in files:
            shutil.copy2(path, snapshot / path.name)
        _write_json(manifest, version)
        # Keep the source snapshot intact when replacing an earlier qualification result.
        _write_json(
            output_path / "seed.json",
            [
                {key: value for key, value in row.items() if key != "qualification"}
                for row in rows
            ],
        )
    definition = build_qualification_stage(
        domain=domain,
        wheels=wheels,
        harbor_judge_setup=harbor_judge_setup,
        run_path=output_path,
        concurrency=concurrency,
    )
    definition.builder.with_seed_dataset(
        _qualification_seed_source(
            json.loads((output_path / "seed.json").read_text(encoding="utf-8"))
        ),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )
    designer = DataDesigner(
        artifact_path=output_path.parent,
        model_providers=[harbor_judge_setup.provider] if harbor_judge_setup else None,
    )
    designer.set_run_config(dd.RunConfig(max_in_flight_tasks=concurrency))
    workflow = designer.compose_workflow(name=output_path.name)
    workflow.add_stage(
        definition.name,
        definition.builder,
        num_records=len(rows),
        allow_empty=True,
        on_success=lambda path: complete_qualification(
            path, [row["input_id"] for row in rows]
        ),
        on_success_version=json.dumps(version, sort_keys=True),
    )
    results = workflow.run(resume=ResumeMode.ALWAYS if reuse else ResumeMode.NEVER)
    metrics = write_metrics(
        results=results,
        path=output_path / "metrics.json",
        workflow_metadata=WorkflowMetadata.model_validate_json(
            (output_path / "workflow-metadata.json").read_text()
        ),
        resume_stage=None,
    )
    if results.count_stage_output_records(definition.name) == 0:
        raise RuntimeError(
            f"No rows were accepted during qualification. Inspect {output_path} "
            "for rejected rows, metrics, and evidence."
        )
    if reuse and (output_path / "dataset").is_dir():
        return output_path / "dataset"
    return package_run(
        results,
        run_path=output_path,
        metrics_path=metrics,
        dataset_format=DatasetFormat.PARQUET,
    ).dataset_path


def qualify(
    input_path: Path = typer.Argument(
        ..., exists=True, file_okay=False, resolve_path=True
    ),
    output_dir: Path = typer.Option(..., "--output-dir", file_okay=False),
    domain_name: str = typer.Option(..., "--domain"),
    wheel: list[Path] = typer.Option(
        ...,
        "--wheel",
        exists=True,
        dir_okay=False,
        resolve_path=True,
        help="Runtime or verifier wheel. Repeat for multiple distributions.",
    ),
    judge_model_config: Path | None = typer.Option(
        None,
        "--judge-model-config",
        exists=True,
        dir_okay=False,
        help="Harbor response judge setup. Required for response checks.",
    ),
    domain_module: str | None = typer.Option(None, "--domain-module"),
    concurrency: int = typer.Option(
        1, "--concurrency", min=1, help="Maximum number of active Harbor trials."
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace this qualification run and its evidence."
    ),
) -> None:
    """Qualify an existing candidate dataset through Harbor."""
    try:
        load_dotenv()
        load_domain_module(domain_module)
        if judge_model_config and judge_model_config.resolve().is_relative_to(
            output_dir.resolve()
        ):
            raise ValueError("Keep the judge setup outside the output directory.")
        dataset = qualify_dataset(
            input_path,
            output_dir,
            domain=get_domain(domain_name),
            wheels=tuple(wheel),
            harbor_judge_setup=load_model_setup(judge_model_config)
            if judge_model_config
            else None,
            concurrency=concurrency,
            overwrite=overwrite,
        )
    except (
        AdapterError,
        DataDesignerError,
        KeyError,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Accepted dataset: {dataset}")
