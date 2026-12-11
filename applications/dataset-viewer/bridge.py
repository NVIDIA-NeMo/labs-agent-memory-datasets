# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load trusted viewer configuration and validate edits with package schemas."""

import json
import os
import sys
from viewer_environment import (
    TaskEnvironment,
    catalog,
    registered_servers,
    validate_environment,
)
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.generators.stages.task.schemas import (
    DatasetTask as BaseDatasetTask,
)
from nemo_memory_datasets.generators.stages.verifier.schemas import Verifier


class DatasetTask(BaseDatasetTask):
    """Validate viewer environment metadata alongside the package task schema."""

    environment: TaskEnvironment | None = None


def run(action, data):
    if action == "model-config":
        from nemo_memory_datasets.model_setup import load_model_setup

        setup = load_model_setup(data)
        provider = setup.provider
        if provider.provider_type != "openai":
            raise ValueError("Viewer drafting requires an openai-compatible provider")
        parameters = setup.model.inference_parameters.generate_kwargs
        timeout = parameters.pop("timeout", 90)
        extra_body = {
            **parameters.pop("extra_body", {}),
            **(provider.extra_body or {}),
        }
        return {
            "base": provider.endpoint,
            "model": setup.model.model,
            "api_key_env": provider.api_key,
            "headers": provider.extra_headers or {},
            "timeout_ms": timeout * 1000,
            "parameters": {**parameters, **extra_body},
        }
    servers = registered_servers()
    if action == "catalog":
        return {
            "domain": os.environ.get("VIEWER_DOMAIN", ""),
            **catalog(data or {}, servers),
        }
    for i, row in enumerate(data, 1):
        try:
            TaskBlueprint.model_validate(row["blueprint"])
            task = DatasetTask.model_validate(row["dataset_task"])
            if "verifier" in row:
                verifier = Verifier.model_validate(row["verifier"])
                if [v.step_id for v in verifier.steps] != [
                    s.step_id for s in task.steps
                ]:
                    raise ValueError("Verifier steps must match task steps in order")
            if task.environment is not None or "tool_state" in row:
                validate_environment(
                    row.get("tool_state", {}),
                    task.environment.model_dump()
                    if task.environment is not None
                    else None,
                    servers,
                )
        except Exception as exc:
            raise ValueError(f"Task {i}: {exc}") from exc
    return {"valid": True}


if __name__ == "__main__":
    try:
        print(json.dumps(run(sys.argv[1], json.load(sys.stdin))))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
