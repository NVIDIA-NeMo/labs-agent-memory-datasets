# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI command for building publishable Harbor dataset packages."""

from pathlib import Path
import os

import typer
from dotenv import load_dotenv
from harbor.models.task.config import (
    NetworkMode,
    NetworkPolicy,
    normalize_allowed_hosts,
)
from nemo_memory_datasets.domains import get_domain, load_domain_module

from nemo_memory_datasets.harbor.adapter import AdapterError, convert_dataset
from nemo_memory_datasets.dataset_lineage import publish_dataset_artifact
from nemo_memory_datasets.wandb_reporting import require_wandb

DEFAULT_OUTPUT_ROOT = Path("harbor-datasets")


def convert(
    input_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
        help="Packaged dataset directory from nemo-memory-datasets generate.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help=(
            "Directory to write the Harbor dataset package. Defaults to "
            "harbor-datasets/<org>/<dataset>."
        ),
    ),
    dataset_name: str = typer.Option(
        ...,
        "--dataset-name",
        help="Publishable Harbor dataset identity in org/name format.",
    ),
    task_ids: list[str] | None = typer.Option(
        None,
        "--task-ids",
        "--task-id",
        help="Exact source task ID to convert. Repeat for multiple IDs.",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        min=1,
        help="Maximum tasks to convert after filtering. Tasks follow source row order.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace an existing output directory with the generated dataset.",
    ),
    wheel: list[Path] = typer.Option(
        [],
        "--wheel",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help=(
            "Wheel for an MCP runtime or verifier dependency. SQL outcome checks "
            "require the nemo-memory-datasets wheel. Repeat for multiple distributions."
        ),
    ),
    domain_name: str | None = typer.Option(
        None,
        "--domain",
        help="Registered domain for tool-backed rows.",
    ),
    domain_module: str | None = typer.Option(
        None,
        "--domain-module",
        help=(
            "Trusted '<module>:<attribute>' reference to an additional "
            "DomainRegistry used for domain lookup."
        ),
    ),
    network_mode: NetworkMode = typer.Option(
        NetworkMode.PUBLIC,
        "--network-mode",
        case_sensitive=False,
        help="Agent environment network policy: public, no-network, or allowlist.",
    ),
    allowed_host: list[str] = typer.Option(
        [],
        "--allowed-host",
        help="Host allowed when --network-mode=allowlist. Repeat for multiple hosts.",
    ),
    wandb_enabled: bool = typer.Option(
        False,
        "--wandb/--no-wandb",
        callback=require_wandb,
        help="Publish dataset conversion lineage to W&B. Requires the wandb extra.",
    ),
    entity: str | None = typer.Option(
        None, "--entity", help="W&B entity. Defaults to $WANDB_ENTITY."
    ),
    project: str | None = typer.Option(
        None, "--project", help="W&B project. Defaults to $WANDB_PROJECT."
    ),
) -> None:
    """Generate a publishable Harbor package from a packaged datagen dataset."""
    errors: tuple[type[Exception], ...] = (
        AdapterError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
    )
    if wandb_enabled:
        from wandb.errors import Error as WandbError

        errors += (WandbError,)

    try:
        load_dotenv()
        output_dir = (output_dir or DEFAULT_OUTPUT_ROOT / dataset_name).absolute()
        allowed_hosts = normalize_allowed_hosts(allowed_host)
        if network_mode == NetworkMode.ALLOWLIST and not allowed_hosts:
            raise ValueError(
                "--network-mode allowlist requires at least one --allowed-host."
            )
        network_policy = NetworkPolicy(
            network_mode=network_mode,
            allowed_hosts=allowed_hosts,
        )
        load_domain_module(domain_module)
        domain = get_domain(domain_name) if domain_name else None
        paths = convert_dataset(
            input_path,
            output_dir,
            dataset_name=dataset_name,
            domain=domain,
            task_ids=task_ids,
            limit=limit,
            overwrite=overwrite,
            wheels=wheel,
            network_policy=network_policy,
        )
        if wandb_enabled:
            url = publish_dataset_artifact(
                output_dir,
                source=input_path,
                entity=entity or os.environ.get("WANDB_ENTITY"),
                project=project or os.environ.get("WANDB_PROJECT"),
                config={
                    "dataset_name": dataset_name,
                    "domain": domain_name,
                    "task_ids": task_ids,
                    "limit": limit,
                    "overwrite": overwrite,
                    "network_policy": network_policy.model_dump(mode="json"),
                },
            )
            if url:
                typer.echo(f"W&B run: {url}")
    except errors as exc:
        message = (
            str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
        )
        typer.echo(message, err=True)
        raise typer.Exit(1) from None
    typer.echo(
        f"Wrote {len(paths)} task(s) as dataset {dataset_name!r} under {output_dir}"
    )
