# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Filtering must preserve generated verifier calls with omitted arguments."""

from data_designer.config.utils.io_helpers import read_parquet_dataset
from data_designer.config.utils.storage_encoding import encode_storage_table
from data_designer.config.utils.storage_schema import JsonStoragePlan
import pandas as pd
import pyarrow.parquet as pq
import pytest

from nemo_memory_datasets.generators.filtering import apply_stage_filter
from nemo_memory_datasets.generators.stages.base import StageFilterCriterion
from nemo_memory_datasets.generators.stages.verifier.schemas import ToolCall


@pytest.mark.parametrize("scores", [[1, 0], [1, 1], [0, 0]])
def test_filter_preserves_oracle_arguments_and_contract(
    verifier_example, tmp_path, scores
):
    verifier = verifier_example.model_copy(deep=True)
    verifier.steps[0].oracle.calls = [
        ToolCall(server="greenhouse", tool="list_plants", arguments={}),
        ToolCall(server="notes", tool="add-note", arguments={"text": "1989"}),
    ]
    expected = verifier.model_dump(mode="json")
    plan = JsonStoragePlan(columns={"verifier": [[]]})
    stage = tmp_path / "stage"
    output = stage / "parquet-files"
    output.mkdir(parents=True)
    for index, score in enumerate(scores):
        frame = pd.DataFrame(
            [{"input_id": str(index), "verifier": expected, "score": score}]
        )
        pq.write_table(encode_storage_table(frame, plan), output / f"{index}.parquet")
    accepted = apply_stage_filter(
        stage_dataset_path=stage,
        stage_name="gate",
        criteria=(StageFilterCriterion(name="score", min_score=1),),
    )
    for path, score in ((accepted, 1), (accepted.with_name("rejected.parquet"), 0)):
        restored = read_parquet_dataset(path)
        assert restored["verifier"].tolist() == [
            expected for value in scores if value == score
        ]
        assert restored.attrs["json_storage"] == plan.model_dump()
