# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a Pydantic model and finalize it into an authoritative model."""

from collections.abc import Callable
from typing import Protocol, Self, TypeVar, cast

from data_designer.engine.models.facade import ModelFacade
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe
from pydantic import BaseModel

GeneratedT = TypeVar("GeneratedT", bound=BaseModel)
GeneratedT_contra = TypeVar(
    "GeneratedT_contra",
    bound=BaseModel,
    contravariant=True,
)
FinalT = TypeVar("FinalT", bound=BaseModel)


class FinalizationProtocol(Protocol[GeneratedT_contra]):
    """Structural contract for converting model output into final data."""

    @classmethod
    def from_generated(cls, generated: GeneratedT_contra) -> Self:
        """Construct authoritative data from a generation-facing value."""
        ...


def generate_final_model(
    *,
    model: ModelFacade,
    prompt: str,
    generation_model: type[GeneratedT],
    final_model: type[FinalT],
    correction_limit: int,
    finalizer: Callable[[GeneratedT], FinalT] | None = None,
) -> FinalT:
    """Generate, finalize, and validate one structured model response.

    A distinct ``final_model`` structurally implements
    :class:`FinalizationProtocol`, unless an explicit ``finalizer`` binds
    runtime context. Candidate-specific ``ValueError`` failures become model
    correction feedback; unexpected failures escape generation.
    """
    recipe = PydanticResponseRecipe(generation_model)
    model_finalizer: type[FinalizationProtocol[GeneratedT]] | None = None
    if finalizer is None and generation_model is not final_model:
        if not callable(getattr(final_model, "from_generated", None)):
            raise TypeError(
                f"{final_model.__name__} must define from_generated() when "
                "generation_model and final_model differ"
            )
        model_finalizer = cast(
            type[FinalizationProtocol[GeneratedT]],
            final_model,
        )

    def _finalize(generated: GeneratedT) -> FinalT:
        if finalizer is not None:
            candidate = finalizer(generated)
        elif model_finalizer is not None:
            candidate = model_finalizer.from_generated(generated)
        else:
            candidate = generated
        return final_model.model_validate(candidate)

    def _parse_and_finalize(response: str) -> FinalT:
        try:
            generated = cast(GeneratedT, recipe.parse(response))
            return _finalize(generated)
        except ValueError as exc:
            raise ParserException(
                "Generated candidate failed finalization\n" + str(exc),
                source=response,
            ) from None

    finalized, _ = model.generate(
        prompt=recipe.apply_recipe_to_user_prompt(prompt),
        parser=_parse_and_finalize,
        max_correction_steps=correction_limit,
    )
    # Keep a hard guard at the helper boundary if a facade bypasses or replaces
    # the supplied parser.
    return final_model.model_validate(finalized)
