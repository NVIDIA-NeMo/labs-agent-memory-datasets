# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blueprint serialization tests."""

import pandas as pd

from nemo_memory_datasets.generators.stages.blueprint.schemas import (
    TaskBlueprint,
)


def test_blueprint_model_accepts_explicit_empty_dependency_lists_after_parquet_roundtrip(
    task_blueprint,
    tmp_path,
):
    blueprint = task_blueprint.model_dump()
    path = tmp_path / "rows.parquet"
    pd.DataFrame([{"blueprint": blueprint}]).to_parquet(path, index=False)
    restored = pd.read_parquet(path).iloc[0]["blueprint"]

    parsed = TaskBlueprint.model_validate(restored)

    assert parsed == task_blueprint
