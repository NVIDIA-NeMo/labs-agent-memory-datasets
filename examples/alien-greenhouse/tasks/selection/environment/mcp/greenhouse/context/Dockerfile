# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12-slim

COPY dist/ /tmp/dist/

RUN pip install --no-cache-dir /tmp/dist/*.whl \
    && rm -rf /tmp/dist
