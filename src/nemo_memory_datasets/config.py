# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration for generation and pipeline stage construction."""

from typing import Annotated, Self

import data_designer.config as dd
from data_designer.config.seed_source_types import SeedSourceT
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.model_setup import ModelSetup


class GenerationConfig(BaseModel):
    """Inputs for dataset generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain: DomainDefinition
    model_setup: ModelSetup
    judge_model_setup: ModelSetup | None = None
    num_records: PositiveInt = Field(default=3, strict=True)
    task_step_values: list[Annotated[int, Field(ge=2, strict=True)]] | None = Field(
        default=None, min_length=1
    )
    seed_source: SeedSourceT | None = None
    run_config: dd.RunConfig = Field(
        default_factory=lambda: dd.RunConfig(max_conversation_correction_steps=3)
    )
    include_trace: bool = False
    resume_stage: str | None = None
    final_stage: str | None = None
    overwrite: bool = False

    @model_validator(mode="after")
    def _validate_model_definitions(self) -> Self:
        generation_provider = self.model_setup.provider
        judge_provider = self.judge_setup.provider
        if (
            judge_provider.name == generation_provider.name
            and judge_provider != generation_provider
        ):
            raise ValueError(
                f"provider {judge_provider.name!r} is defined differently by "
                "model_setup and judge_model_setup; use matching provider "
                "definitions or distinct provider names"
            )
        if (
            self.model.alias == self.judge_model.alias
            and self.model != self.judge_model
        ):
            raise ValueError(
                f"Model alias {self.model.alias!r} has conflicting definitions. "
                "Use distinct aliases for different generator and judge configurations."
            )
        return self

    @property
    def model(self) -> dd.ModelConfig:
        return self.model_setup.model

    @property
    def judge_setup(self) -> ModelSetup:
        return self.judge_model_setup or self.model_setup

    @property
    def judge_model(self) -> dd.ModelConfig:
        return self.judge_setup.model

    @property
    def model_configs(self) -> list[dd.ModelConfig]:
        return list(
            {model.alias: model for model in (self.model, self.judge_model)}.values()
        )

    @property
    def model_providers(self) -> list[dd.ModelProvider]:
        return list(
            {
                setup.provider.name: setup.provider
                for setup in (self.model_setup, self.judge_setup)
            }.values()
        )
