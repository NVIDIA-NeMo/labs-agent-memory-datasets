# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small wheel archives for packaging contract tests."""

from pathlib import Path
import zipfile


def write_test_wheel(
    root: Path,
    distribution: str = "nemo-memory-datasets",
    *,
    requires_dist: tuple[str, ...] = (),
) -> Path:
    normalized = distribution.replace("-", "_")
    dist_info = f"{normalized}-1.0.0.dist-info"
    path = root / f"{normalized}-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.4\nName: {distribution}\nVersion: 1.0.0\n"
            + "".join(f"Requires-Dist: {value}\n" for value in requires_dist),
        )
        archive.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(f"{dist_info}/RECORD", "")
        if distribution == "nemo-memory-datasets":
            for module in (
                "nemo_memory_datasets/tool_servers/server.py",
                "nemo_memory_datasets/domains/example/alien_greenhouse/tool_servers/server.py",
            ):
                archive.writestr(module, "# supplied wheel marker\n")
    return path
