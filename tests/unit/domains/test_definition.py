# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain definition validation tests."""

import pytest

from nemo_memory_datasets.domains import DomainDefinition


def test_early_rules_reject_generated_state():
    with pytest.raises(ValueError, match="environment_dynamics_hint"):
        DomainDefinition(
            name="notes",
            input_columns=(),
            scenario_prompt="Describe a record review.",
            environment_rules="{{ tool_state }}",
        )
