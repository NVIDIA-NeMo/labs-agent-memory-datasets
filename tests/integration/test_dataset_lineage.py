# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for generation, conversion, and benchmark artifact links."""

import os
import shutil
from unittest.mock import ANY, MagicMock, Mock, call

import pytest
import wandb
from dirhash import dirhash
from harbor.models.dataset.manifest import DatasetInfo, DatasetManifest

from nemo_memory_datasets.dataset_lineage import (
    log_generated_dataset_artifact,
    publish_dataset_artifact,
    use_dataset_artifact,
)


@pytest.fixture
def run():
    run = MagicMock(
        spec=wandb.Run,
        entity="team",
        project="project",
        url="https://wandb.example.test/run",
    )
    run.settings = wandb.Settings(mode="online")
    return run


@pytest.fixture
def api(monkeypatch):
    api = Mock()
    api.artifact_exists.return_value = True
    # Replaces W&B session or API creation while testing real manifests and content hashes. Add a client boundary in dataset lineage.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(wandb, "Api", Mock(return_value=api))
    return api


@pytest.fixture
def conversion(run, tmp_path, monkeypatch):
    run.__enter__.return_value = run
    # Replaces W&B session or API creation while testing real manifests and content hashes. Add a client boundary in dataset lineage.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(wandb, "init", Mock(return_value=run))
    monkeypatch.setenv("WANDB_DATA_DIR", str(tmp_path / "wandb-data"))
    return run


@pytest.fixture
def dataset(tmp_path):
    directory = tmp_path / "harbor"
    directory.mkdir()
    manifest = DatasetManifest(dataset=DatasetInfo(name="team/dataset"))
    (directory / "dataset.toml").write_text(manifest.to_toml())
    (directory / "instruction.md").write_text("Complete the request.")
    return directory


def test_generation_conversion_benchmark_chain(tmp_path, dataset, conversion, api):
    source = tmp_path / "generated"
    source.mkdir()
    (source / "output.json").write_text("[]")
    generation = Mock()
    log_generated_dataset_artifact(run=generation, directory=source)
    generated = generation.log_artifact.call_args.args[0]
    assert generated.name == f"generated-dataset-{dirhash(source, 'sha256')}"
    assert not generated.manifest.entries

    api.artifact.return_value = generated
    assert publish_dataset_artifact(dataset, source=source) == conversion.url
    conversion.use_artifact.assert_called_once_with(generated)
    conversion.__exit__.assert_called_once_with(None, None, None)
    converted = conversion.log_artifact.call_args.args[0]
    assert converted.name == f"harbor-dataset-{dirhash(dataset, 'sha256')}"
    assert list(converted.manifest.entries) == ["dataset.toml"]

    copied = tmp_path / "copied"
    shutil.copytree(dataset, copied)
    os.utime(copied / "instruction.md", (1, 1))
    benchmark = Mock(entity="team", project="project")
    benchmark.settings.mode = "online"
    api.artifact.return_value = converted
    use_dataset_artifact(run=benchmark, directory=copied)
    assert api.artifact.call_args_list == [
        call(f"team/project/{generated.name}:latest", type="dataset"),
        call(f"team/project/{converted.name}:latest", type="dataset"),
    ]
    benchmark.use_artifact.assert_called_once_with(converted)
    benchmark.finish.assert_not_called()


def test_conversion_preserves_lookup_error(dataset, conversion, api):
    error = wandb.CommError("Lookup failed")
    api.artifact_exists.side_effect = error

    with pytest.raises(wandb.CommError, match="Lookup failed") as caught:
        publish_dataset_artifact(dataset, source=dataset)

    assert caught.value is error
    conversion.__exit__.assert_called_once_with(wandb.CommError, error, ANY)
    conversion.log_artifact.assert_not_called()


def test_changed_content_has_no_previous_artifact(dataset, run, api):
    original_name = f"team/project/harbor-dataset-{dirhash(dataset, 'sha256')}:latest"
    api.artifact_exists.side_effect = lambda name, **_: name == original_name
    (dataset / "instruction.md").write_text("Complete another request.")

    use_dataset_artifact(run=run, directory=dataset)

    assert api.artifact_exists.call_args.args[0] != original_name
    run.use_artifact.assert_not_called()


@pytest.mark.parametrize("case", ["offline", "disabled", "unpublished", "no-manifest"])
def test_benchmark_without_upstream_link(dataset, run, api, case):
    if case in {"offline", "disabled"}:
        run.settings.mode = case
    elif case == "no-manifest":
        (dataset / "dataset.toml").unlink()
    else:
        api.artifact_exists.return_value = False

    use_dataset_artifact(run=run, directory=dataset)

    if case == "unpublished":
        api.artifact_exists.assert_called_once()
    else:
        wandb.Api.assert_not_called()
    run.use_artifact.assert_not_called()


def test_offline_conversion_skips_lookup(dataset, conversion, api):
    conversion.settings.mode = "offline"

    publish_dataset_artifact(dataset, source=dataset)

    wandb.Api.assert_not_called()
    conversion.use_artifact.assert_not_called()
    conversion.log_artifact.assert_called_once()
    conversion.__exit__.assert_called_once_with(None, None, None)


def test_benchmark_rejects_invalid_manifest_before_lookup(dataset, run, api):
    (dataset / "dataset.toml").write_text("tasks = []")

    with pytest.raises(ValueError):
        use_dataset_artifact(run=run, directory=dataset)

    wandb.Api.assert_not_called()
    run.use_artifact.assert_not_called()
