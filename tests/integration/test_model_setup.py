# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for caller-owned model setup configuration."""

from pathlib import Path

import pytest
import yaml

from nemo_memory_datasets.model_setup import load_model_setup


def _write_setup(
    path: Path,
    *,
    endpoint: str = "https://models.example.com/v1",
    model_name: str = "example/generation-model",
    provider_name: str = "example-endpoint",
    model_provider: str | None = None,
    extra: dict | None = None,
) -> Path:
    setup = {
        "provider": {
            "name": provider_name,
            "endpoint": endpoint,
            "provider_type": "openai",
            "api_key": "MODEL_API_KEY",
        },
        "model": {
            "alias": "generation",
            "model": model_name,
            "provider": model_provider or provider_name,
            "inference_parameters": {
                "temperature": 0.5,
                "max_tokens": 4096,
                "timeout": 120,
            },
        },
    }
    if extra:
        setup.update(extra)
    path.write_text(yaml.safe_dump(setup), encoding="utf-8")
    return path


def test_load_model_setup_uses_only_the_configured_endpoint(tmp_path: Path) -> None:
    path = _write_setup(tmp_path / "model.yaml")

    setup = load_model_setup(path)

    assert setup.provider.name == "example-endpoint"
    assert setup.provider.endpoint == "https://models.example.com/v1"
    assert setup.provider.api_key == "MODEL_API_KEY"
    assert setup.model.alias == "generation"
    assert setup.model.provider == setup.provider.name


def test_model_setups_with_identical_aliases_are_independent(tmp_path: Path) -> None:
    first = load_model_setup(
        _write_setup(
            tmp_path / "first.yaml",
            endpoint="https://first.example.com/v1",
            model_name="example/first-model",
        )
    )
    second = load_model_setup(
        _write_setup(
            tmp_path / "second.yaml",
            endpoint="https://second.example.com/v1",
            model_name="example/second-model",
        )
    )

    assert first.provider.name == second.provider.name == "example-endpoint"
    assert first.model.alias == second.model.alias == "generation"
    assert first.provider.endpoint == "https://first.example.com/v1"
    assert second.provider.endpoint == "https://second.example.com/v1"
    assert first.model.model == "example/first-model"
    assert second.model.model == "example/second-model"


def test_load_model_setup_rejects_provider_mismatch(tmp_path: Path) -> None:
    path = _write_setup(
        tmp_path / "mismatch.yaml",
        model_provider="different-endpoint",
    )

    with pytest.raises(ValueError) as error:
        load_model_setup(path)

    assert str(path) in str(error.value)
    assert "model.provider" in str(error.value)


def test_load_model_setup_rejects_non_chat_model(tmp_path: Path) -> None:
    path = _write_setup(tmp_path / "embedding.yaml")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    loaded["model"]["inference_parameters"] = {
        "generation_type": "embedding",
    }
    path.write_text(yaml.safe_dump(loaded), encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_model_setup(path)

    assert str(path) in str(error.value)
    assert "chat-completion" in str(error.value)


def test_load_model_setup_rejects_extra_root_key(tmp_path: Path) -> None:
    path = _write_setup(tmp_path / "extra.yaml", extra={"unexpected": True})

    with pytest.raises(ValueError) as error:
        load_model_setup(path)

    assert str(path) in str(error.value)
    assert "unexpected" in str(error.value)


def test_load_model_setup_requires_provider(tmp_path: Path) -> None:
    path = _write_setup(tmp_path / "missing-provider.yaml")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    del loaded["provider"]
    path.write_text(yaml.safe_dump(loaded), encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_model_setup(path)

    assert str(path) in str(error.value)
    assert "provider" in str(error.value)


def test_load_model_setup_reports_malformed_yaml(tmp_path: Path) -> None:
    path = tmp_path / "malformed.yaml"
    path.write_text("provider: [", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_model_setup(path)

    assert str(path) in str(error.value)
    assert "Invalid YAML" in str(error.value)


@pytest.mark.parametrize("source_name", ["missing.yaml", "."])
def test_load_model_setup_reports_unreadable_path(
    tmp_path: Path, source_name: str
) -> None:
    source = tmp_path / source_name

    with pytest.raises(ValueError) as error:
        load_model_setup(source)

    assert str(source) in str(error.value)
    assert "Unable to read" in str(error.value)
