# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory probe schema tests."""

import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.stages.verifier.probes import MemoryProbe


def test_memory_probe_describes_expected_memory_directly():
    probe = MemoryProbe(
        probe_id="durable-fact",
        expected_in="write",
        description="Database connection timeouts cause errors under load.",
    )

    assert probe.model_dump() == {
        "probe_id": "durable-fact",
        "expected_in": "write",
        "description": "Database connection timeouts cause errors under load.",
    }


@pytest.mark.parametrize("probe_id", ["durable: fact", "x" * 65])
def test_memory_probe_rejects_rewardkit_incompatible_id(probe_id: str) -> None:
    with pytest.raises(ValidationError):
        MemoryProbe(
            probe_id=probe_id,
            expected_in="write",
            description="Database connection timeouts cause errors under load.",
        )
