# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run direct scenario and blueprint feedback columns through native DD."""

import json
import re
from collections import Counter

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import pytest
from data_designer.engine.models.clients.adapters.openai_compatible import (
    OpenAICompatibleClient,
)
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from data_designer.interface import DataDesigner
import pandas as pd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.generators.workflow import build_generation_workflow
from nemo_memory_datasets.generators.stages.scenario.quality import (
    SCENARIO_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.generators.stages.blueprint.quality import (
    TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC,
)

CASES = ("initial", "scenario", "blueprint", "exhaust")
RUBRICS = (SCENARIO_SEMANTIC_QUALITY_RUBRIC, TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC)


def blueprint(case):
    return {
        "title": f"{case}: Remember a track",
        "description": f"{case}: Save a track and recall it later.",
        "stressors": ["continuity_recall"],
        "dependencies": [
            {
                "dependency_id": "choice",
                "fact": "The selected track is Rain.",
                "written_in_step_index": 1,
                "read_in_step_indices": [2],
            }
        ],
        "step_briefs": [
            {
                "summary": "Save Rain.",
                "key_details": [f"case={case}: Save the selected track."],
                "write_dependency_ids": ["choice"],
                "read_dependency_ids": [],
            },
            {
                "summary": "Recall the saved track.",
                "key_details": [
                    f"case={case}: Name the earlier choice without restating it."
                ],
                "write_dependency_ids": [],
                "read_dependency_ids": ["choice"],
            },
        ],
    }


@pytest.mark.parametrize("shared_model", [False, True])
def test_direct_stages_repair_before_filtering(tmp_path, monkeypatch, shared_model):
    calls = Counter()

    async def completion(client, request):
        prompt = "\n".join(
            block["text"]
            for message in request.messages
            for block in message["content"]
        )
        match = re.search(
            r"<response_schema>\s*(\{.*?\})\s*</response_schema>", prompt, re.S
        )
        schema = json.loads(match[1]) if match else {}
        case = next(
            (
                case
                for case in CASES
                if f"case={case}" in prompt or f"{case}: " in prompt
            ),
            "initial",
        )
        rubric = next(
            (
                rubric
                for rubric in RUBRICS
                if set(schema.get("properties", ()))
                == {criterion.name for criterion in rubric.criteria}
            ),
            None,
        )
        kind = rubric.name if rubric is not None else schema.get("title")
        calls[case, kind] += 1
        attempt = calls[case, kind]
        if rubric is not None:
            rejected = (
                case == "exhaust"
                or (
                    (case == "scenario" and rubric is SCENARIO_SEMANTIC_QUALITY_RUBRIC)
                    or (
                        case == "blueprint"
                        and rubric is TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC
                    )
                )
                and "REPAIRED-CANDIDATE" not in prompt
            )
            value = {
                criterion.name: {
                    "score": int(not rejected),
                    "reasoning": "Revise this candidate.",
                }
                for criterion in rubric.criteria
            }
        elif kind == "GeneratedScenario":
            value = {
                "description": f"case={case}: Remember a plant choice."
                + (" REPAIRED-CANDIDATE" if attempt > 1 else "")
            }
            if attempt > 1:
                assert "Failed judge criteria:" in prompt
        elif kind == "TaskBlueprint":
            value = blueprint(case)
            if case == "blueprint":
                if attempt == 1:
                    value["dependencies"][0]["written_in_step_index"] = 2
                elif attempt == 2:
                    assert "Validation feedback:" in prompt
                else:
                    assert "Failed judge criteria:" in prompt
                    value["description"] += " REPAIRED-CANDIDATE"
        else:
            return ChatCompletionResponse(message=AssistantMessage(content="OK"))
        return ChatCompletionResponse(
            message=AssistantMessage(content=json.dumps(value))
        )

    # DataDesigner constructs clients internally; replace the provider boundary.
    # Offline model boundary: fixed responses exercise real generation, repair, filtering, and serialization without inference requests. Replace with an explicit client seam if this boundary is refactored.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(OpenAICompatibleClient, "acompletion", completion)
    provider = dd.ModelProvider(
        name="test",
        endpoint="http://localhost",
        provider_type="openai",
        api_key="unused",
    )
    models = {
        alias: dd.ModelConfig(
            alias=alias, model=alias, provider="test", skip_health_check=True
        )
        for alias in ("writer", "judge")
    }
    seed = tmp_path / "seed.parquet"
    pd.DataFrame({"case": CASES}).to_parquet(seed)
    designer = DataDesigner(artifact_path=tmp_path, model_providers=[provider])
    designer.set_run_config(
        dd.RunConfig(
            buffer_size=4,
            max_conversation_correction_steps=2,
            max_conversation_restarts=0,
        )
    )
    domain = greenhouse_domain.model_copy(
        update={
            "input_columns": (),
            "scenario_prompt": "Describe a broad memory goal for case={{ case }}.",
        }
    )
    workflow = build_generation_workflow(
        designer,
        name="direct-feedback",
        config=GenerationConfig(
            domain=domain,
            seed_source=dd.LocalFileSeedSource(path=str(seed)),
            task_step_values=[2],
            include_trace=True,
            num_records=4,
            run_config=designer.run_config,
            model_setup=ModelSetup(provider=provider, model=models["writer"]),
            judge_model_setup=ModelSetup(
                provider=provider,
                model=models["writer"] if shared_model else models["judge"],
            ),
        ),
    )
    result = workflow.run(targets="task-blueprint-generation")
    rows = result.load_dataset()
    assert set(rows["case"]) == set(CASES) - {"exhaust"}
    by_case = rows.set_index("case")
    assert by_case.loc["scenario", "scenario_description__attempts"] == 2
    assert by_case.loc["blueprint", "blueprint__attempts"] == 3
    assert calls["exhaust", "GeneratedScenario"] == 3
    assert calls["blueprint", "TaskBlueprint"] == 3
    assert calls["blueprint", TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC.name] == 2
    for _, row in rows.iterrows():
        assert isinstance(row["scenario_description"], str)
        assert row["blueprint"]["dependencies"][0]["written_in_step_index"] == 1
        for name in (
            "scenario_description",
            "blueprint",
            *(rubric.name for rubric in RUBRICS),
        ):
            attempts = (
                row[f"{name}__attempts"]
                if name in {"scenario_description", "blueprint"}
                else 1
            )
            assert len(row[f"{name}__trace"]) == 2 * attempts
            assert row[f"{name}__trace"][-1]["role"] == "assistant"
            assert isinstance(row[f"{name}__trace"][-1]["content"][0]["text"], str)
