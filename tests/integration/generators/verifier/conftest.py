# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared verifier test state."""

import pytest
from tests.domain_fixture import greenhouse_seed


@pytest.fixture
def greenhouse_state() -> dict:
    return greenhouse_seed().model_dump(mode="json")
