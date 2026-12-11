# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Link generated and Harbor datasets by content without uploading their bytes."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from dirhash import dirhash
from harbor.models.dataset.manifest import DatasetManifest

if TYPE_CHECKING:
    import wandb


def log_generated_dataset_artifact(run: "wandb.Run", directory: Path) -> None:
    """Log an empty artifact named by the generated dataset's directory hash."""
    import wandb

    artifact = wandb.Artifact(
        name=f"generated-dataset-{dirhash(directory, 'sha256')}", type="dataset"
    )
    run.log_artifact(artifact)


def publish_dataset_artifact(
    directory: Path,
    *,
    source: Path | None = None,
    entity: str | None = None,
    project: str | None = None,
    config: dict[str, Any] | None = None,
) -> str | None:
    """Link the source dataset artifact to a Harbor dataset manifest."""
    with _create_run(directory, entity=entity, project=project, config=config) as run:
        if source is not None:
            _use_artifact_if_exists(run, source)
        _log_manifest(run, directory)
        url = run.url
    return str(url) if url else None


def use_dataset_artifact(run: "wandb.Run", directory: Path) -> None:
    """Link a local Harbor dataset to an existing run in the same W&B project.

    Skip lookup for offline runs or datasets without a manifest.
    A missing artifact leaves the run without an upstream link.
    The caller owns run creation and cleanup.
    """
    manifest_path = directory / "dataset.toml"
    if run.settings.mode in {"offline", "disabled"} or not manifest_path.is_file():
        return
    DatasetManifest.from_toml_file(manifest_path)
    _use_artifact_if_exists(run, directory, prefix="harbor-dataset")


def _create_run(
    directory: Path,
    *,
    entity: str | None,
    project: str | None,
    config: dict[str, Any] | None,
) -> "wandb.Run":
    import wandb

    run = wandb.init(
        entity=entity,
        project=project,
        name=f"{directory.name}-conversion",
        job_type="dataset-conversion",
        config=config,
    )
    if run is None:
        raise RuntimeError("wandb.init() returned None")
    return run


def _use_artifact_if_exists(
    run: "wandb.Run", source: Path, *, prefix: str = "generated-dataset"
) -> None:
    import wandb

    if run.settings.mode in {"offline", "disabled"}:
        return
    digest = dirhash(source, "sha256")
    name = f"{run.entity}/{run.project}/{prefix}-{digest}:latest"
    api = wandb.Api()
    if api.artifact_exists(name, type="dataset"):
        run.use_artifact(api.artifact(name, type="dataset"))


def _log_manifest(run: "wandb.Run", directory: Path) -> None:
    import wandb

    manifest_path = directory / "dataset.toml"
    DatasetManifest.from_toml_file(manifest_path)
    artifact = wandb.Artifact(
        name=f"harbor-dataset-{dirhash(directory, 'sha256')}", type="dataset"
    )
    artifact.add_file(str(manifest_path), name="dataset.toml")
    run.log_artifact(artifact)
