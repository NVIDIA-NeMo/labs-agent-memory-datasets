# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier serialization tests."""

import pandas as pd
import pyarrow.parquet as pq
from data_designer.config.utils.io_helpers import read_parquet_dataset
from data_designer.config.utils.storage_encoding import encode_storage_table
from data_designer.config.utils.storage_schema import JsonStoragePlan

from nemo_memory_datasets.generators.stages.verifier import Verifier


def test_verifier_round_trips_through_parquet(verifier_example, tmp_path):
    verifier = verifier_example
    path = tmp_path / "verifier.parquet"
    frame = pd.DataFrame([{"verifier": verifier.model_dump(mode="json")}])
    pq.write_table(
        encode_storage_table(frame, JsonStoragePlan(columns={"verifier": [[]]})),
        path,
    )

    restored = Verifier.model_validate(read_parquet_dataset(path).iloc[0]["verifier"])

    assert restored == verifier
