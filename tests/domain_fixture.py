# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic greenhouse inputs shared by framework tests."""

from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseGeneration,
    GreenhouseSeed,
)


def greenhouse_generation() -> GreenhouseGeneration:
    return GreenhouseGeneration.model_validate(
        {
            "species": [
                {
                    "ref": "s1",
                    "name": "Vela",
                    "seed_light": "dim",
                    "sprout_light": "bright",
                },
                {
                    "ref": "s2",
                    "name": "Orin",
                    "seed_light": "bright",
                    "sprout_light": "dim",
                },
            ],
            "plants": [
                {"name": "A1", "species_ref": "s1"},
                {"name": "A2", "species_ref": "s1"},
                {"name": "B1", "species_ref": "s2"},
                {"name": "C1", "species_ref": "s1"},
                {"name": "C2", "species_ref": "s1"},
            ],
        }
    )


def greenhouse_seed() -> GreenhouseSeed:
    return GreenhouseSeed.from_generated(greenhouse_generation())
