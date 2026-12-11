# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for CLI helper behavior."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import pytest
import yaml
from typer.testing import CliRunner
from typer.main import get_command

from nemo_memory_datasets import DatasetFormat, GenerationResult
from nemo_memory_datasets.cli import (
    _format_config_error,
    _format_elapsed_duration,
    app,
)
from nemo_memory_datasets.model_setup import ModelSetup


TEST_PROVIDER = dd.ModelProvider(
    name="test-provider",
    endpoint="https://models.example.test/v1",
    provider_type="openai",
    api_key="TEST_MODEL_API_KEY",
)
TEST_MODEL = dd.ModelConfig(
    alias="test-model",
    model="partner/test-model",
    provider=TEST_PROVIDER.name,
    inference_parameters=dd.ChatCompletionInferenceParams(
        temperature=0.5,
        max_tokens=4096,
        timeout=120,
    ),
)
TEST_MODEL_SETUP = ModelSetup(provider=TEST_PROVIDER, model=TEST_MODEL)
JUDGE_PROVIDER = dd.ModelProvider(
    name="judge-provider",
    endpoint="https://judges.example.test/v1",
    provider_type="openai",
    api_key="JUDGE_MODEL_API_KEY",
)
JUDGE_MODEL = TEST_MODEL.model_copy(
    update={
        "alias": "judge-model",
        "model": "partner/judge-model",
        "provider": JUDGE_PROVIDER.name,
    }
)
JUDGE_MODEL_SETUP = ModelSetup(provider=JUDGE_PROVIDER, model=JUDGE_MODEL)


@pytest.fixture
def mock_convert_dataset():
    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.harbor.cli.convert_dataset", autospec=True
    ) as action:
        action.return_value = []
        yield action


@pytest.fixture
def mock_qualify_dataset(tmp_path):
    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.qualification.qualify_dataset", autospec=True
    ) as action:
        action.return_value = tmp_path / "output/dataset"
        yield action


@pytest.fixture
def mock_run_calibration(tmp_path):
    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.calibration.run_calibration", autospec=True
    ) as action:
        action.return_value = tmp_path / "output"
        yield action


@pytest.fixture
def mock_generate_dataset(tmp_path):
    def complete(config, *, name, output_format):
        run_path = tmp_path / (name or config.domain.name)
        return GenerationResult(
            dataset_path=run_path / "dataset",
            run_path=run_path,
            metrics_path=run_path / "metrics.json",
            num_records=config.num_records,
        )

    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.cli.generate_dataset", autospec=True, side_effect=complete
    ) as action:
        yield action


@pytest.fixture
def mock_publish_generation_metrics():
    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.cli.publish_generation_metrics", autospec=True
    ) as action:
        action.return_value = "https://wandb.example.test/run/1"
        yield action


@pytest.fixture
def candidate_dataset(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "input.json").write_text("[]")
    return source


@pytest.fixture
def runtime_wheel(tmp_path):
    wheel = tmp_path / "runtime.whl"
    wheel.touch()
    return wheel


@pytest.fixture
def invalid_judge_setup_file(tmp_path):
    model = tmp_path / "bad-model.yaml"
    model.write_text("provider: null\nmodel: null\n")
    return model


def _model_file(tmp_path, setup=TEST_MODEL_SETUP, name="model.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(setup.model_dump(mode="json")))
    return str(path)


def test_format_elapsed_duration():
    assert _format_elapsed_duration(12.34) == "12.3 seconds"
    assert _format_elapsed_duration(90.0) == "1.5 minutes"


def test_generate_help_and_root_commands():
    result = CliRunner().invoke(app, ["generate", "--help"], env={"COLUMNS": "120"})
    assert result.exit_code == 0
    options = {
        option
        for param in get_command(app).commands["generate"].params
        for option in (*param.opts, *param.secondary_opts)
    }
    for option in (
        "--domain",
        "--domain-module",
        "--seed-data",
        "--task-step-values",
        "--format",
        "--name",
        "--final-stage",
        "--resume-stage",
        "--overwrite",
        "--no-overwrite",
        "--wandb",
        "--no-wandb",
        "--model-config",
        "--judge-model-config",
    ):
        assert option in options
    root = CliRunner().invoke(app, ["--help"])
    assert root.exit_code == 0
    for command in (
        "generate",
        "convert",
        "list-domains",
        "qualify",
        "calibrate-judge",
    ):
        assert command in root.output


def test_generate_requires_model_config():
    result = CliRunner().invoke(
        app,
        [
            "generate",
            "--domain",
            "alien-greenhouse",
        ],
    )
    assert result.exit_code == 2
    assert "Missing option '--model-config'" in result.output


def test_list_domains_loads_real_domain_module(tmp_path):
    module = tmp_path / "example_domains.py"
    module.write_text(
        "from nemo_memory_datasets.domains.registry import DomainRegistry\n"
        "from nemo_memory_datasets.domains.example.alien_greenhouse.domain import greenhouse_domain\n"
        "DOMAIN_REGISTRY = DomainRegistry()\n"
        "DOMAIN_REGISTRY.register(greenhouse_domain.model_copy("
        "update={'name': 'fixture-domain'}))\n"
    )
    # Isolate the process-wide registry and imported module from other tests.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from nemo_memory_datasets.cli import app; app()",
            "list-domains",
            "--domain-module",
            "example_domains:DOMAIN_REGISTRY",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "fixture-domain" in result.stdout.splitlines()


def test_list_domains_reports_domain_module_import_error():
    result = CliRunner().invoke(
        app, ["list-domains", "--domain-module", "missing_test_domains:DOMAIN_REGISTRY"]
    )
    assert result.exit_code == 1
    assert (
        "Could not import domain registry module 'missing_test_domains'"
        in result.output
    )


@pytest.mark.parametrize("task_step_values", [None, [2], [4, 8, 12]])
def test_generate_passes_registered_domain_and_model_setup(
    tmp_path,
    cli_runner,
    mock_generate_dataset,
    task_step_values,
):
    args = [
        "generate",
        "--domain",
        "alien-greenhouse",
        "--model-config",
        _model_file(tmp_path),
        "--judge-model-config",
        _model_file(tmp_path, JUDGE_MODEL_SETUP, "judge.yaml"),
        "--no-wandb",
    ]
    if task_step_values is not None:
        args += ["--task-step-values", ",".join(map(str, task_step_values))]

    result = cli_runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    mock_generate_dataset.assert_called_once()
    (config,) = mock_generate_dataset.call_args.args
    assert config.domain.name == "alien-greenhouse"
    assert config.domain.mcp_servers
    assert config.model_setup == TEST_MODEL_SETUP
    assert config.judge_model_setup == JUDGE_MODEL_SETUP
    assert config.task_step_values == task_step_values
    assert mock_generate_dataset.call_args.kwargs == {
        "name": None,
        "output_format": DatasetFormat.JSON,
    }
    assert "Wrote 3 task(s)" in result.output


def test_generate_passes_seed_and_run_options(
    tmp_path, cli_runner, mock_generate_dataset
):
    source = tmp_path / "seed.jsonl"
    source.write_text('{"partner_id":"example"}\n')

    result = cli_runner.invoke(
        app,
        [
            "generate",
            "--domain",
            "alien-greenhouse",
            "--model-config",
            _model_file(tmp_path),
            "--seed-data",
            str(source),
            "--num-records",
            "2",
            "--name",
            "custom-run",
            "--format",
            "parquet",
            "--final-stage",
            "task-generation",
            "--resume-stage",
            "task-generation",
            "--overwrite",
            "--trace",
            "--no-wandb",
        ],
    )

    assert result.exit_code == 0, result.output
    mock_generate_dataset.assert_called_once()
    (config,) = mock_generate_dataset.call_args.args
    assert config.seed_source.path == str(source)
    assert config.num_records == 2
    assert config.include_trace and config.overwrite
    assert config.final_stage == config.resume_stage == "task-generation"
    assert mock_generate_dataset.call_args.kwargs == {
        "name": "custom-run",
        "output_format": DatasetFormat.PARQUET,
    }
    assert str(tmp_path / "custom-run" / "metrics.json") in result.output


def test_generate_reports_unsupported_seed_file(
    tmp_path, cli_runner, mock_generate_dataset
):
    source = tmp_path / "seed.txt"
    source.write_text("unsupported")

    result = cli_runner.invoke(
        app,
        [
            "generate",
            "--domain",
            "alien-greenhouse",
            "--model-config",
            _model_file(tmp_path),
            "--seed-data",
            str(source),
            "--no-wandb",
        ],
    )

    assert result.exit_code == 1
    assert "Dataset files must be in parquet, csv, or jsonl/json" in result.output
    mock_generate_dataset.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Generation did not return a dataset."),
        OSError("Cannot write dataset"),
    ],
)
def test_generate_reports_api_failure(
    tmp_path, cli_runner, mock_generate_dataset, error
):
    mock_generate_dataset.side_effect = error

    result = cli_runner.invoke(
        app,
        [
            "generate",
            "--domain",
            "alien-greenhouse",
            "--model-config",
            _model_file(tmp_path),
            "--no-wandb",
        ],
    )

    assert result.exit_code == 1
    assert str(error) in result.output
    mock_generate_dataset.assert_called_once()


@pytest.mark.parametrize("retained", [None, "verifier"])
@pytest.mark.parametrize("enabled", [True, False])
def test_generate_reports_result_and_publishes_only_new_runs(
    tmp_path,
    cli_runner,
    mock_generate_dataset,
    mock_publish_generation_metrics,
    retained,
    enabled,
):
    run_path = tmp_path / "alien-greenhouse"
    mock_generate_dataset.side_effect = None
    mock_generate_dataset.return_value = GenerationResult(
        dataset_path=run_path / "dataset",
        run_path=run_path,
        metrics_path=run_path / "metrics.json",
        num_records=3,
        retained_final_stage=retained,
    )

    result = cli_runner.invoke(
        app,
        [
            "generate",
            "--domain",
            "alien-greenhouse",
            "--model-config",
            _model_file(tmp_path),
            "--tag",
            "test",
            "--note",
            "Test context",
            *(["--wandb"] if enabled else []),
        ],
        env={"WANDB_ENTITY": "test-entity", "WANDB_PROJECT": "test-project"},
    )

    assert result.exit_code == 0, result.output
    mock_generate_dataset.assert_called_once()
    if enabled and retained is None:
        mock_publish_generation_metrics.assert_called_once_with(
            run_path / "metrics.json",
            entity="test-entity",
            project="test-project",
            run_name="alien-greenhouse",
            tags=["test"],
            notes="Test context",
            config=mock_generate_dataset.call_args.args[0],
            output_format=DatasetFormat.JSON,
        )
        assert "W&B run: https://wandb.example.test/run/1" in result.output
    else:
        mock_publish_generation_metrics.assert_not_called()
    if retained:
        assert (
            "No-op generation: retained completed run through 'verifier'"
            in result.output
        )
        assert "Retained 3 task(s)" in result.output
    else:
        assert "Wrote 3 task(s)" in result.output


def test_generate_rejects_wandb_without_sdk_before_generation(
    tmp_path, cli_runner, monkeypatch, mock_generate_dataset
):
    # Simulate an installation without the optional wandb extra.
    # nosemgrep: test-implementation-patch
    monkeypatch.setitem(sys.modules, "wandb", None)

    result = cli_runner.invoke(
        app,
        [
            "generate",
            "--domain",
            "alien-greenhouse",
            "--model-config",
            _model_file(tmp_path),
            "--wandb",
        ],
    )

    assert result.exit_code == 2
    assert "nemo-memory-datasets[wandb]" in result.output
    mock_generate_dataset.assert_not_called()


def test_config_error_unwraps_key_error_message():
    assert _format_config_error(KeyError("Unknown domain.")) == "Unknown domain."


@pytest.mark.parametrize(
    "value",
    [
        "1",
        "4,1",
        "0",
        "-1",
        "1.5",
        "abc",
        "",
        "4,0",
        "4,-1",
        "4,abc",
        "4,",
        ",4",
        "4,,8",
    ],
)
def test_generate_rejects_invalid_task_step_values(
    tmp_path, cli_runner, mock_generate_dataset, value
):
    result = cli_runner.invoke(
        app,
        [
            "generate",
            "--domain",
            "alien-greenhouse",
            "--model-config",
            _model_file(tmp_path),
            "--task-step-values",
            value,
            "--no-wandb",
        ],
    )

    assert result.exit_code == 2
    assert "--task-step-values" in result.output
    mock_generate_dataset.assert_not_called()


@pytest.mark.parametrize("with_judge", [False, True])
def test_qualify_passes_options_and_reports_accepted_dataset(
    tmp_path,
    cli_runner,
    candidate_dataset,
    runtime_wheel,
    mock_qualify_dataset,
    with_judge,
):
    output = tmp_path / "output"
    second_wheel = tmp_path / "second.whl"
    second_wheel.touch()
    args = [
        "qualify",
        str(candidate_dataset),
        "--output-dir",
        str(output),
        "--domain",
        "alien-greenhouse",
        "--wheel",
        str(runtime_wheel),
        "--wheel",
        str(second_wheel),
        "--concurrency",
        "3",
        "--overwrite",
    ]
    if with_judge:
        args += [
            "--judge-model-config",
            _model_file(tmp_path, JUDGE_MODEL_SETUP, "judge.yaml"),
        ]

    result = cli_runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    mock_qualify_dataset.assert_called_once_with(
        candidate_dataset,
        output,
        domain=greenhouse_domain,
        wheels=(runtime_wheel, second_wheel),
        harbor_judge_setup=JUDGE_MODEL_SETUP if with_judge else None,
        concurrency=3,
        overwrite=True,
    )
    assert f"Accepted dataset: {output / 'dataset'}" in result.output
    assert not output.exists()


def test_calibrate_passes_parsed_model_and_expectations(
    tmp_path,
    cli_runner,
    candidate_dataset,
    mock_run_calibration,
):
    output = tmp_path / "output"
    expected = tmp_path / "expected.json"
    expected.write_text('{"a":"accept"}')

    result = cli_runner.invoke(
        app,
        [
            "calibrate-judge",
            "--input",
            str(candidate_dataset / "input.json"),
            "--output",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--judge-model",
            _model_file(tmp_path),
            "--expectations",
            str(expected),
            "--stage",
            "task-generation",
            "--trace",
        ],
    )

    assert result.exit_code == 0, result.output
    mock_run_calibration.assert_called_once_with(
        input_path=candidate_dataset / "input.json",
        output_path=output,
        domain=greenhouse_domain,
        judge_setup=TEST_MODEL_SETUP,
        stage_names=["task-generation"],
        expectations_path=expected,
        trace=True,
    )
    assert f"Calibration saved to {output}" in result.output
    assert not output.exists()


def test_qualify_loads_environment_before_workflow(
    tmp_path,
    cli_runner,
    candidate_dataset,
    runtime_wheel,
    mock_qualify_dataset,
):
    args = [
        "qualify",
        str(candidate_dataset),
        "--output-dir",
        str(tmp_path / "output"),
        "--domain",
        "alien-greenhouse",
        "--wheel",
        str(runtime_wheel),
    ]
    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.qualification.load_dotenv", autospec=True
    ) as load_environment:

        def qualify(*args, **kwargs):
            load_environment.assert_called_once_with()
            return mock_qualify_dataset.return_value

        mock_qualify_dataset.side_effect = qualify
        result = cli_runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    mock_qualify_dataset.assert_called_once()
    load_environment.assert_called_once_with()


def test_calibrate_loads_environment_before_workflow(
    tmp_path,
    cli_runner,
    candidate_dataset,
    mock_run_calibration,
):
    args = [
        "calibrate-judge",
        "--input",
        str(candidate_dataset / "input.json"),
        "--output",
        str(tmp_path / "output"),
        "--domain",
        "alien-greenhouse",
        "--judge-model",
        _model_file(tmp_path),
    ]
    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.calibration.load_dotenv", autospec=True
    ) as load_environment:

        def calibrate(*args, **kwargs):
            load_environment.assert_called_once_with()
            return mock_run_calibration.return_value

        mock_run_calibration.side_effect = calibrate
        result = cli_runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    mock_run_calibration.assert_called_once()
    load_environment.assert_called_once_with()


@pytest.mark.parametrize(
    "error", [ValueError("Invalid candidate"), OSError("Cannot write output")]
)
def test_convert_reports_workflow_failure(
    tmp_path,
    cli_runner,
    candidate_dataset,
    mock_convert_dataset,
    error,
):
    output = tmp_path / "output"
    mock_convert_dataset.side_effect = error

    result = cli_runner.invoke(
        app,
        [
            "convert",
            str(candidate_dataset),
            "--dataset-name",
            "test/example",
            "--output-dir",
            str(output),
            "--no-wandb",
        ],
    )

    assert result.exit_code == 1
    assert str(error) in result.output
    assert isinstance(result.exception, SystemExit)
    mock_convert_dataset.assert_called_once()
    assert not output.exists()


@pytest.mark.parametrize(
    "error", [ValueError("Invalid candidate"), OSError("Cannot write output")]
)
def test_qualify_reports_workflow_failure(
    tmp_path,
    cli_runner,
    candidate_dataset,
    runtime_wheel,
    mock_qualify_dataset,
    error,
):
    output = tmp_path / "output"
    mock_qualify_dataset.side_effect = error

    result = cli_runner.invoke(
        app,
        [
            "qualify",
            str(candidate_dataset),
            "--output-dir",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--wheel",
            str(runtime_wheel),
        ],
    )

    assert result.exit_code == 1
    assert str(error) in result.output
    assert isinstance(result.exception, SystemExit)
    mock_qualify_dataset.assert_called_once()
    assert not output.exists()


@pytest.mark.parametrize(
    "error", [ValueError("Invalid candidate"), OSError("Cannot write output")]
)
def test_calibrate_reports_workflow_failure(
    tmp_path,
    cli_runner,
    candidate_dataset,
    mock_run_calibration,
    error,
):
    output = tmp_path / "output"
    mock_run_calibration.side_effect = error

    result = cli_runner.invoke(
        app,
        [
            "calibrate-judge",
            "--input",
            str(candidate_dataset / "input.json"),
            "--output",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--judge-model",
            _model_file(tmp_path),
        ],
    )

    assert result.exit_code == 1
    assert str(error) in result.output
    assert isinstance(result.exception, SystemExit)
    mock_run_calibration.assert_called_once()
    assert not output.exists()


def test_qualify_rejects_invalid_judge_setup_before_workflow(
    tmp_path,
    cli_runner,
    candidate_dataset,
    runtime_wheel,
    mock_qualify_dataset,
    invalid_judge_setup_file,
):
    output = tmp_path / "output"

    result = cli_runner.invoke(
        app,
        [
            "qualify",
            str(candidate_dataset),
            "--output-dir",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--wheel",
            str(runtime_wheel),
            "--judge-model-config",
            str(invalid_judge_setup_file),
        ],
    )

    assert result.exit_code == 1
    assert "provider" in result.output and "model" in result.output
    mock_qualify_dataset.assert_not_called()
    assert not output.exists()


def test_calibrate_rejects_invalid_judge_setup_before_workflow(
    tmp_path,
    cli_runner,
    candidate_dataset,
    mock_run_calibration,
    invalid_judge_setup_file,
):
    output = tmp_path / "output"

    result = cli_runner.invoke(
        app,
        [
            "calibrate-judge",
            "--input",
            str(candidate_dataset / "input.json"),
            "--output",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--judge-model",
            str(invalid_judge_setup_file),
        ],
    )

    assert result.exit_code == 1
    assert "provider" in result.output and "model" in result.output
    mock_run_calibration.assert_not_called()
    assert not output.exists()


def test_qualify_rejects_judge_setup_inside_output_before_execution(
    tmp_path,
    cli_runner,
    candidate_dataset,
    runtime_wheel,
    mock_qualify_dataset,
):
    output = tmp_path / "output"
    output.mkdir()
    model = _model_file(output)
    before = Path(model).read_bytes()

    result = cli_runner.invoke(
        app,
        [
            "qualify",
            str(candidate_dataset),
            "--output-dir",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--wheel",
            str(runtime_wheel),
            "--judge-model-config",
            model,
            "--overwrite",
        ],
    )

    assert result.exit_code == 1
    assert "Keep the judge setup outside the output directory" in result.output
    mock_qualify_dataset.assert_not_called()
    assert Path(model).read_bytes() == before
