/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

/** Real Zstandard Parquet, including nested structs, produced without checked-in binary artifacts. */
export function parquetFixture(rows: unknown[], jsonStorage?: unknown, encode = false): Buffer {
  return execFileSync(
    process.env.VIEWER_PYTHON ?? fileURLToPath(new URL("../../.venv/bin/python", import.meta.url)),
    [
      "-c",
      `
import sys, json, pyarrow as pa, pyarrow.parquet as pq
sink = pa.BufferOutputStream()
data = json.load(sys.stdin)
if data["encode"]:
    import pandas as pd
    from data_designer.config.utils.storage_encoding import encode_storage_table
    from data_designer.config.utils.storage_schema import JsonStoragePlan
    table = encode_storage_table(pd.DataFrame(data["rows"]), JsonStoragePlan.model_validate(data["storage"]))
else:
    table = pa.Table.from_pylist(data["rows"])
if data["storage"] is not None and not data["encode"]:
    table = table.replace_schema_metadata({b"data_designer.json_storage": json.dumps(data["storage"]).encode()})
pq.write_table(table, sink, compression="zstd")
sys.stdout.buffer.write(sink.getvalue().to_pybytes())
`,
    ],
    { input: JSON.stringify({ rows, storage: jsonStorage ?? null, encode }), maxBuffer: 32 * 1024 * 1024 },
  );
}
