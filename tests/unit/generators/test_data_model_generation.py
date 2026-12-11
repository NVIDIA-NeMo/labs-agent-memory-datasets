# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for reusable generation-to-final-model conversion."""

from typing import Self
from unittest.mock import create_autospec

from data_designer.engine.models.facade import ModelFacade

from data_designer.engine.models.parsers.errors import ParserException
from pydantic import BaseModel
import pytest

from nemo_memory_datasets.generators.data_model_generation import generate_final_model


class GeneratedRecord(BaseModel):
    value: str


class FinalRecord(BaseModel):
    value: str
    runtime_owned: str

    @classmethod
    def from_generated(cls, generated: GeneratedRecord) -> Self:
        return cls(value=generated.value, runtime_owned="derived")


def _parsing_model() -> ModelFacade:
    model = create_autospec(ModelFacade, instance=True, spec_set=True)
    model.generate.side_effect = lambda **kwargs: (
        kwargs["parser"]('```json\n{"value": "candidate"}\n```'),
        [],
    )
    return model


def test_generate_final_model_finalizes_and_revalidates_candidate() -> None:
    model = _parsing_model()

    result = generate_final_model(
        model=model,
        prompt="Generate one record.",
        generation_model=GeneratedRecord,
        final_model=FinalRecord,
        correction_limit=4,
    )

    assert result == FinalRecord(value="candidate", runtime_owned="derived")
    assert model.generate.call_args.kwargs["max_correction_steps"] == 4
    assert "GeneratedRecord" in model.generate.call_args.kwargs["prompt"]


def test_generate_final_model_accepts_contextual_finalizer() -> None:
    model = _parsing_model()

    result = generate_final_model(
        model=model,
        prompt="Generate one record.",
        generation_model=GeneratedRecord,
        final_model=FinalRecord,
        correction_limit=4,
        finalizer=lambda generated: FinalRecord(
            value=generated.value,
            runtime_owned="bound context",
        ),
    )

    assert result == FinalRecord(value="candidate", runtime_owned="bound context")


def test_generate_final_model_returns_candidate_error_as_correction_feedback() -> None:
    class RejectingFinalRecord(FinalRecord):
        @classmethod
        def from_generated(cls, generated: GeneratedRecord) -> Self:
            raise ValueError(f"{generated.value} cannot be finalized")

    model = _parsing_model()

    with pytest.raises(ParserException, match="candidate cannot be finalized"):
        generate_final_model(
            model=model,
            prompt="Generate one record.",
            generation_model=GeneratedRecord,
            final_model=RejectingFinalRecord,
            correction_limit=3,
        )


def test_generate_final_model_does_not_hide_systemic_failure() -> None:
    class BrokenFinalRecord(FinalRecord):
        @classmethod
        def from_generated(cls, generated: GeneratedRecord) -> Self:
            raise RuntimeError(f"failed to process {generated.value}")

    model = _parsing_model()

    with pytest.raises(RuntimeError, match="failed to process candidate"):
        generate_final_model(
            model=model,
            prompt="Generate one record.",
            generation_model=GeneratedRecord,
            final_model=BrokenFinalRecord,
            correction_limit=3,
        )


def test_generate_final_model_returns_schema_invalid_output_as_correction_feedback() -> (
    None
):
    class InvalidFinalRecord(BaseModel):
        value: str
        runtime_owned: str

        @classmethod
        def from_generated(cls, generated: GeneratedRecord) -> dict[str, str]:
            return {"value": generated.value}

    model = _parsing_model()

    with pytest.raises(ParserException, match="runtime_owned"):
        generate_final_model(
            model=model,
            prompt="Generate one record.",
            generation_model=GeneratedRecord,
            final_model=InvalidFinalRecord,
            correction_limit=3,
        )


def test_generate_final_model_requires_finalizer_for_distinct_models() -> None:
    class MissingFinalizer(BaseModel):
        value: str

    model = create_autospec(ModelFacade, instance=True, spec_set=True)

    with pytest.raises(TypeError, match="must define from_generated"):
        generate_final_model(
            model=model,
            prompt="Generate one record.",
            generation_model=GeneratedRecord,
            final_model=MissingFinalizer,
            correction_limit=3,
        )

    model.generate.assert_not_called()


def test_generate_final_model_keeps_same_model_path_simple() -> None:
    model = create_autospec(ModelFacade, instance=True, spec_set=True)
    model.generate.return_value = GeneratedRecord(value="candidate"), []

    result = generate_final_model(
        model=model,
        prompt="Generate one record.",
        generation_model=GeneratedRecord,
        final_model=GeneratedRecord,
        correction_limit=3,
    )

    assert result == GeneratedRecord(value="candidate")
