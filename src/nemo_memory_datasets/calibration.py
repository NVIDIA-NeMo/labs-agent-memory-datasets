# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate current quality judges against frozen input records."""

from enum import Enum
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Literal

import data_designer.config as dd
from data_designer.engine.resources.seed_reader import LocalFileSeedReader
from data_designer.engine.secret_resolver import EnvironmentResolver
from data_designer.errors import DataDesignerError
from data_designer.interface import (
    CompositeWorkflow,
    CompositeWorkflowResults,
    DataDesigner,
    ResumeMode,
    SkippedStageResult,
)
from data_designer.interface.errors import DataDesignerWorkflowError
from dotenv import load_dotenv
from pydantic import TypeAdapter
import typer

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import INPUT_ID_COLUMN
from nemo_memory_datasets.domains import (
    DomainDefinition,
    get_domain,
    load_domain_module,
)
from nemo_memory_datasets.generators.filtering import (
    filter_criteria_version,
    make_stage_filter_callback,
)
from nemo_memory_datasets.generators.stages.base import Stage, StageFilterCriterion
from nemo_memory_datasets.generators.stages.blueprint import (
    TASK_BLUEPRINT_STAGE_NAME,
    build_blueprint_stage,
)
from nemo_memory_datasets.generators.stages.scenario import (
    SCENARIO_STAGE_NAME,
    build_scenario_stage,
)
from nemo_memory_datasets.generators.quality import binary_judge_filter_criteria
from nemo_memory_datasets.generators.structured_column import (
    GenerationWithFeedbackConfig,
    JudgeFeedback,
)
from nemo_memory_datasets.generators.stages.task import (
    TASK_STAGE_NAME,
    build_task_stage,
)
from nemo_memory_datasets.model_setup import ModelSetup, load_model_setup


class QualityStage(str, Enum):
    SCENARIO = SCENARIO_STAGE_NAME
    BLUEPRINT = TASK_BLUEPRINT_STAGE_NAME
    TASK = TASK_STAGE_NAME


def _seed_ids(source: dd.LocalFileSeedSource) -> list[str]:
    reader = LocalFileSeedReader()
    reader.attach(source, EnvironmentResolver())
    batches = reader.create_batch_reader(
        batch_size=1000, index_range=None, shuffle=False
    )
    ids = [
        input_id
        for batch in iter(batches.read_next_batch, None)
        for input_id in batch.to_pandas()[INPUT_ID_COLUMN]
    ]
    if not ids:
        raise ValueError("The input dataset contains no records.")
    has_invalid_ids = any(not isinstance(value, str) or not value for value in ids)
    if has_invalid_ids or len(set(ids)) != len(ids):
        raise ValueError("Input records must have unique, nonempty input_id values.")
    return ids


def _load_expectations(
    path: Path | None, input_ids: list[str]
) -> dict[str, Literal["accept", "reject"] | None]:
    """Read expected decisions and ensure they refer to known input records."""
    expectations = (
        TypeAdapter(dict[str, Literal["accept", "reject"] | None]).validate_json(
            path.read_bytes()
        )
        if path is not None
        else {}
    )
    unknown = expectations.keys() - set(input_ids)
    if unknown:
        raise ValueError(
            f"Expectations refer to unknown input_id values: {sorted(unknown)}"
        )
    return expectations


def _prepare_outputs(
    *,
    input_path: Path,
    output_path: Path,
    domain_name: str,
    stage_names: list[str],
    expectations: dict[str, Literal["accept", "reject"] | None] | None,
) -> Path:
    """Save the frozen input and provenance, capturing Git state before any writes."""
    # Capture checkout state before this run creates untracked output files.
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=Path(__file__).parent,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    output_path.mkdir(parents=True, exist_ok=False)
    # Preserve the artifact bytes; Data Designer owns parsing and seed validation.
    frozen_input = output_path / "input" / input_path.name
    frozen_input.parent.mkdir()
    shutil.copyfile(input_path, frozen_input)
    with frozen_input.open("rb") as source_file:
        input_sha256 = hashlib.file_digest(source_file, "sha256").hexdigest()
    if expectations is not None:
        (output_path / "expectations.json").write_text(
            json.dumps(expectations, indent=2) + "\n", encoding="utf-8"
        )
    (output_path / "provenance.json").write_text(
        json.dumps(
            {
                "domain": domain_name,
                "judge_stages": stage_names,
                "input_source": str(input_path),
                "input_sha256": input_sha256,
                "repository_revision": revision,
                "repository_dirty": dirty,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return frozen_input


def _stage_judges(stage: Stage) -> list[JudgeFeedback]:
    """Read all judges registered on a stage's feedback columns."""
    return [
        judge
        for column in stage.builder.get_column_configs()
        if isinstance(column, dd.CustomColumnConfig)
        and isinstance(column.generator_params, GenerationWithFeedbackConfig)
        for judge in column.generator_params.judges
    ]


def _build_calibration_workflow(
    *,
    stages: list[Stage],
    frozen_input: Path,
    output_path: Path,
    judge_setup: ModelSetup,
    num_records: int,
) -> CompositeWorkflow:
    """Run selected stages' judges and pass accepted records downstream."""
    designer = DataDesigner(
        artifact_path=output_path.parent,
        model_providers=[judge_setup.provider],
    )
    workflow = designer.compose_workflow(name=output_path.name)
    for index, stage in enumerate(stages):
        builder = dd.DataDesignerConfigBuilder(model_configs=[judge_setup.model])
        criteria: tuple[StageFilterCriterion, ...] = ()
        for judge in _stage_judges(stage):
            calibrated = judge.model_copy(deep=True)
            calibrated.column.name = f"calibration__{judge.column.name}"
            calibrated.column.model_alias = judge_setup.model.alias
            builder.add_column(calibrated.column)
            criteria += tuple(
                criterion.model_copy(
                    update={"name": f"{judge.column.name}.{criterion.name}"}
                )
                for criterion in binary_judge_filter_criteria(calibrated)
            )
        if index == 0:
            builder.with_seed_dataset(
                dd.LocalFileSeedSource(path=str(frozen_input)),
                sampling_strategy=dd.SamplingStrategy.ORDERED,
            )
        workflow.add_stage(
            stage.name,
            builder,
            num_records=num_records if index == 0 else None,
            allow_empty=True,
            on_success=make_stage_filter_callback(
                stage_name=stage.name, criteria=criteria
            ),
            on_success_version=filter_criteria_version(criteria),
        )
    return workflow


def _save_results(
    *,
    results: CompositeWorkflowResults,
    stages: list[Stage],
    input_ids: list[str],
    expectations: dict[str, Literal["accept", "reject"] | None],
    output_path: Path,
) -> None:
    """Check completeness and expectations, save decisions, then export survivors."""
    accepted_ids = set(input_ids)
    decisions_by_stage = {}
    for stage in stages:
        evaluated = results[stage.name]
        if isinstance(evaluated, SkippedStageResult):
            continue
        evaluated_ids = evaluated.load_dataset()[INPUT_ID_COLUMN].tolist()
        if (
            len(evaluated_ids) != len(accepted_ids)
            or set(evaluated_ids) != accepted_ids
        ):
            raise ValueError(
                f"Incomplete calibration for stage {stage.name!r}: expected each of "
                f"{len(accepted_ids)} upstream records once, got {len(evaluated_ids)} results. "
                f"Inspect {output_path}."
            )
        accepted_ids = set(results.load_stage_output(stage.name)[INPUT_ID_COLUMN])
        decisions_by_stage[stage.name] = {
            input_id: "accept" if input_id in accepted_ids else "reject"
            for input_id in evaluated_ids
        }
    comparisons = [
        {
            "input_id": input_id,
            "expected": expectations.get(input_id),
            "actual": "accept" if input_id in accepted_ids else "reject",
            "stage_decisions": {
                stage.name: decisions_by_stage.get(stage.name, {}).get(
                    input_id, "not_evaluated"
                )
                for stage in stages
            },
        }
        for input_id in input_ids
    ]
    mismatches = [
        row
        for row in comparisons
        if row["expected"] is not None and row["expected"] != row["actual"]
    ]
    (output_path / "decisions.json").write_text(
        json.dumps(comparisons, indent=2) + "\n", encoding="utf-8"
    )
    if mismatches:
        raise ValueError(
            f"Regression: {len(mismatches)} unexpected decisions. Inspect {output_path / 'decisions.json'}."
        )
    try:
        results.export(output_path / "dataset", format="parquet")
    except DataDesignerWorkflowError as exc:
        final_stage = results[results.final_stage_name]
        if not isinstance(final_stage, SkippedStageResult):
            raise
        raise ValueError(
            f"Calibration stopped: stage {final_stage.upstream_stage!r} accepted no records, "
            f"so final stage {results.final_stage_name!r} was skipped. "
            f"Inspect {output_path} for decisions.json, the frozen input, evaluated records, and filter reports."
        ) from exc


def run_calibration(
    *,
    input_path: Path,
    output_path: Path,
    domain: DomainDefinition,
    judge_setup: ModelSetup,
    stage_names: list[str] | None = None,
    expectations_path: Path | None = None,
    trace: bool = False,
) -> Path:
    """Run selected judges in pipeline order and filter after each stage."""
    selected_stages = {QualityStage(name) for name in (stage_names or QualityStage)}
    input_path = input_path.expanduser().resolve(strict=True)
    output_path = output_path.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Calibration output already exists: {output_path}")
    input_ids = _seed_ids(dd.LocalFileSeedSource(path=str(input_path)))
    expectations = _load_expectations(expectations_path, input_ids)

    builders = {
        QualityStage.SCENARIO: build_scenario_stage,
        QualityStage.BLUEPRINT: build_blueprint_stage,
        QualityStage.TASK: build_task_stage,
    }
    config = GenerationConfig(
        domain=domain,
        model_setup=judge_setup,
        num_records=len(input_ids),
        include_trace=trace,
    )
    stages = [
        build(config) for name, build in builders.items() if name in selected_stages
    ]
    frozen_input = _prepare_outputs(
        input_path=input_path,
        output_path=output_path,
        domain_name=domain.name,
        stage_names=[stage.name for stage in stages],
        expectations=expectations if expectations_path is not None else None,
    )
    workflow = _build_calibration_workflow(
        stages=stages,
        frozen_input=frozen_input,
        output_path=output_path,
        judge_setup=judge_setup,
        num_records=len(input_ids),
    )
    results = workflow.run(resume=ResumeMode.NEVER)
    _save_results(
        results=results,
        stages=stages,
        input_ids=input_ids,
        expectations=expectations,
        output_path=output_path,
    )
    return output_path


def calibrate_judge(
    input_path: Path = typer.Option(
        ..., "--input", exists=True, dir_okay=False, readable=True
    ),
    output_path: Path = typer.Option(..., "--output", help="New output directory."),
    domain_name: str = typer.Option(..., "--domain"),
    judge_model: Path = typer.Option(..., "--judge-model", exists=True, dir_okay=False),
    stages: list[QualityStage] | None = typer.Option(
        None,
        "--stage",
        help="Stages whose judges to evaluate. Repeat for a subset; omit to run all.",
    ),
    expectations: Path | None = typer.Option(
        None, "--expectations", exists=True, dir_okay=False
    ),
    domain_module: str | None = typer.Option(None, "--domain-module"),
    trace: bool = typer.Option(False, "--trace"),
) -> None:
    """Score frozen stage inputs using current guidance and optional expectations."""
    try:
        load_dotenv()
        load_domain_module(domain_module)
        output = run_calibration(
            input_path=input_path,
            output_path=output_path,
            domain=get_domain(domain_name),
            judge_setup=load_model_setup(judge_model),
            stage_names=[stage.value for stage in stages] if stages else None,
            expectations_path=expectations,
            trace=trace,
        )
    except (DataDesignerError, KeyError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Calibration saved to {output}")
