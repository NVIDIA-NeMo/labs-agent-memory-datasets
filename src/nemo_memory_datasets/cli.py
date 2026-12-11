# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for memory dataset generation and conversion."""

import os
from pathlib import Path
from time import perf_counter

import typer
import data_designer.config as dd
from data_designer.errors import DataDesignerError
from dotenv import load_dotenv

from nemo_memory_datasets.calibration import calibrate_judge
from nemo_memory_datasets.qualification import qualify
from nemo_memory_datasets.domains import get_domain, list_domains, load_domain_module
from nemo_memory_datasets.model_setup import load_model_setup
from nemo_memory_datasets.generation import (
    DatasetFormat,
    GenerationConfig,
    generate_dataset,
)
from nemo_memory_datasets.harbor.cli import convert
from nemo_memory_datasets.wandb_reporting import (
    publish_generation_metrics,
    require_wandb,
)

app = typer.Typer(
    add_completion=False,
    help="Generate and convert NeMo memory benchmark datasets.",
    no_args_is_help=True,
)
app.command()(convert)
app.command()(qualify)
app.command()(calibrate_judge)


def _format_elapsed_duration(seconds: float) -> str:
    """Render an elapsed duration in seconds or minutes."""
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    minutes = seconds / 60
    return f"{minutes:.1f} minutes"


def _format_config_error(exc: Exception) -> str:
    """Render generation exceptions without KeyError repr quotes."""
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def _parse_task_step_values(value: str | None) -> list[int] | None:
    """Parse comma-separated task step counts of at least two."""
    if value is None:
        return None
    try:
        values = [int(part) for part in value.split(",")]
        if any(step < 2 for step in values):
            raise ValueError
    except ValueError:
        raise typer.BadParameter(
            "Expected comma-separated integers of at least 2, e.g. 4,8,12.",
            param_hint="--task-step-values",
        ) from None
    return values


@app.command()
def generate(
    domain_name: str = typer.Option(
        ...,
        "--domain",
        help="Registered domain name. Use list-domains to see available domains.",
    ),
    domain_module: str | None = typer.Option(
        None,
        "--domain-module",
        help=(
            "Trusted '<module>:<attribute>' reference to an additional "
            "DomainRegistry used for domain lookup."
        ),
    ),
    seed_data: Path | None = typer.Option(
        None,
        "--seed-data",
        exists=True,
        dir_okay=False,
        file_okay=True,
        readable=True,
        resolve_path=True,
        help="Optional Data Designer seed file (CSV, Parquet, JSON, or JSONL).",
    ),
    num_records: int = typer.Option(3, help="Number of tasks to generate."),
    task_step_values: str | None = typer.Option(
        None,
        "--task-step-values",
        metavar="COUNTS",
        help=(
            "Comma-separated task step counts (minimum 2), e.g. --task-step-values 4,8,12. "
            "Sampled uniformly; omit to sample from the default counts 2,3,4,5."
        ),
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        help="Run name. Defaults to <domain>.",
    ),
    output_format: DatasetFormat = typer.Option(
        DatasetFormat.JSON,
        "--format",
        case_sensitive=False,
        help="Terminal dataset format.",
    ),
    resume_stage: str | None = typer.Option(
        None,
        "--resume-stage",
        help=(
            "Reuse compatible earlier stages and run from this stage, inclusive, "
            "through --final-stage or the workflow end. Requires --overwrite if "
            "the existing run has already reached this stage."
        ),
    ),
    final_stage: str | None = typer.Option(
        None,
        "--final-stage",
        help="Stop after this workflow stage, inclusive.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite/--no-overwrite",
        help=(
            "Regenerate stages. Without --resume-stage, discard existing "
            "stages and generate from scratch."
        ),
    ),
    trace: bool = typer.Option(False, help="Include Data Designer trace output."),
    model_config: Path = typer.Option(
        ...,
        "--model-config",
        exists=True,
        dir_okay=False,
        file_okay=True,
        readable=True,
        resolve_path=True,
        help="YAML file containing the model provider and model for this run.",
    ),
    judge_model_config: Path | None = typer.Option(
        None,
        "--judge-model-config",
        exists=True,
        dir_okay=False,
        file_okay=True,
        readable=True,
        resolve_path=True,
        help=(
            "Optional YAML model setup for every LLM-as-a-judge column. "
            "Defaults to --model-config."
        ),
    ),
    wandb_enabled: bool = typer.Option(
        False,
        "--wandb/--no-wandb",
        callback=require_wandb,
        help=(
            "Publish generation metrics to W&B after a successful run. "
            "Requires the wandb extra."
        ),
    ),
    wandb_entity: str | None = typer.Option(
        None,
        "--entity",
        help="W&B entity. Defaults to $WANDB_ENTITY.",
    ),
    wandb_project: str | None = typer.Option(
        None,
        "--project",
        help="W&B project. Defaults to $WANDB_PROJECT.",
    ),
    wandb_tags: list[str] | None = typer.Option(
        None,
        "--tag",
        help="W&B tag. Repeat this option to attach multiple tags.",
    ),
    notes: str | None = typer.Option(
        None, "--note", help="Experiment context to store in the W&B run notes."
    ),
) -> None:
    """Generate tasks through a composed domain -> scenario -> task workflow."""
    try:
        load_dotenv()
        started_at = perf_counter()
        load_domain_module(domain_module)
        domain = get_domain(domain_name)
        seed_source = (
            dd.LocalFileSeedSource(path=str(seed_data))
            if seed_data is not None
            else None
        )
        config = GenerationConfig(
            domain=domain,
            model_setup=load_model_setup(model_config),
            judge_model_setup=(
                load_model_setup(judge_model_config)
                if judge_model_config is not None
                else None
            ),
            num_records=num_records,
            task_step_values=_parse_task_step_values(task_step_values),
            seed_source=seed_source,
            include_trace=trace,
            final_stage=final_stage,
            resume_stage=resume_stage,
            overwrite=overwrite,
        )
    except (DataDesignerError, KeyError, ValueError) as exc:
        typer.echo(_format_config_error(exc), err=True)
        raise typer.Exit(1) from None

    try:
        typer.echo(
            f"Generating {num_records} task(s) with domain '{domain_name}' "
            f"as {output_format.value}..."
        )
        result = generate_dataset(
            config,
            name=name,
            output_format=output_format,
        )
        is_noop = result.retained_final_stage is not None
        if is_noop:
            typer.echo(
                f"\nNo-op generation: retained completed run through "
                f"'{result.retained_final_stage}'. Pass --overwrite to regenerate."
            )
        verb = "Retained" if is_noop else "Wrote"
        preposition = "at" if is_noop else "to"
        typer.echo(
            f"\n{verb} {result.num_records} task(s) {preposition} {result.dataset_path}"
        )
        typer.echo(f"{verb} run {preposition} {result.run_path}")
        typer.echo(f"{verb} metrics {preposition} {result.metrics_path}")
        if wandb_enabled and not is_noop:
            wandb_url = publish_generation_metrics(
                result.metrics_path,
                entity=wandb_entity or os.environ.get("WANDB_ENTITY"),
                project=wandb_project or os.environ.get("WANDB_PROJECT"),
                run_name=result.run_path.name,
                tags=wandb_tags,
                notes=notes,
                config=config,
                output_format=output_format,
            )
            if wandb_url is not None:
                typer.echo(f"W&B run: {wandb_url}")
        elif wandb_enabled:
            typer.echo("Skipped W&B logging because generation was a no-op.")
        typer.echo(
            f"{'Validated existing' if is_noop else 'Generated'} dataset in "
            f"{_format_elapsed_duration(perf_counter() - started_at)}"
        )
    except (DataDesignerError, KeyError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"\n{_format_config_error(exc)}", err=True)
        raise typer.Exit(1) from None


@app.command(name="list-domains")
def list_domains_cmd(
    domain_module: str | None = typer.Option(
        None,
        "--domain-module",
        help=(
            "Trusted '<module>:<attribute>' reference to an additional "
            "DomainRegistry used for domain lookup."
        ),
    ),
) -> None:
    """List available domain names."""
    try:
        load_domain_module(domain_module)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    for name in list_domains():
        typer.echo(name)
