# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-owned model and provider configuration."""

from pathlib import Path
from typing import Self

import data_designer.config as dd
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator


class ModelSetup(BaseModel):
    """One model and provider endpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: dd.ModelProvider
    model: dd.ModelConfig

    @model_validator(mode="after")
    def _validate_pipeline_compatibility(self) -> Self:
        if self.model.provider != self.provider.name:
            raise ValueError(
                f"model.provider ({self.model.provider!r}) must match "
                f"provider.name ({self.provider.name!r})"
            )
        if self.model.generation_type != dd.GenerationType.CHAT_COMPLETION:
            raise ValueError(
                "datagen generation stages require model generation_type "
                "'chat-completion'"
            )
        return self


def load_model_setup(path: str | Path) -> ModelSetup:
    """Load a model setup from YAML with source-aware errors."""
    source = Path(path)
    try:
        contents = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read model setup {source}: {exc}") from exc

    try:
        loaded = yaml.safe_load(contents)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in model setup {source}: {exc}") from exc

    try:
        return ModelSetup.model_validate(loaded)
    except ValidationError as exc:
        raise ValueError(f"Invalid model setup {source}: {exc}") from exc
