# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify packaged solutions through Harbor and retain the evidence."""

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from harbor.models.task.config import ArtifactConfig
from harbor.models.trial.result import TrialResult
from harbor.models.task.task import Task
from harbor.models.trial.config import (
    AgentConfig,
    TaskConfig,
    TrialConfig,
    VerifierConfig,
)
from harbor.models.verifier.result import VerifierResult
from harbor.trial.trial import Trial
from harbor.verifier.verifier import Verifier as HarborVerifier
from pydantic import BaseModel, ValidationError
from data_designer.config.utils.io_helpers import serialize_data

from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.generators.stages.qualification.schemas import (
    CandidateReport,
    StepReport,
)
from nemo_memory_datasets.generators.stages.verifier.checks import (
    AgentResponseIncludesCheck,
    CheckSuite,
    ToolStateCheck,
)
from nemo_memory_datasets.generators.stages.verifier.schemas import Verifier
from nemo_memory_datasets.harbor.adapter import (
    AdapterError,
    convert_records,
    _step_verifier_artifacts,
)
from nemo_memory_datasets.generators.stages.task.schemas import DatasetTask
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.tool_servers.sql import QueryError, evaluate_query


def _write_json(path: Path, value: Any) -> None:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json", exclude_unset=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_data(value, indent=2) + "\n", encoding="utf-8")


def evaluate_state(suite: CheckSuite, artifacts: Path) -> dict:
    """Check each outcome against the state at the start and end of this step."""
    checks = []
    for check in suite.checks:
        if not isinstance(check, ToolStateCheck):
            continue
        directory = artifacts / "tool-state" / check.server
        before = directory / "before.sqlite"
        result: dict[str, Any] = {
            "check_id": check.check_id,
            "role": check.role,
            "server": check.server,
        }
        try:
            result["initial"] = evaluate_query(before, check.query, before=before)
            result["final"] = evaluate_query(
                directory / "state.sqlite", check.query, before=before
            )
        except QueryError as exc:
            result["error"] = str(exc)
        checks.append(result)
    outcomes = [check for check in checks if check["role"] == "outcome"]
    reason = "passed"
    if any("error" in check for check in checks):
        reason = "invalid_check"
    elif any(
        not check["final"] or (check["role"] == "invariant" and not check["initial"])
        for check in checks
    ):
        reason = "failed_check"
    elif outcomes and any(check["initial"] for check in outcomes):
        reason = "outcome_already_true"
    return {"reason": reason, "checks": checks}


def _criterion_scores(detail: dict) -> list[dict]:
    scores = list(detail.get("criteria", []))
    for component in detail.get("components", []):
        scores.extend(_criterion_scores(component["detail"]))
    return scores


class QualificationVerifier(HarborVerifier):
    """Add transition checks to Harbor's standard verifier."""

    async def verify(self) -> VerifierResult:
        report = StepReport(status=None, reason=None)
        try:
            return await self._qualify(report)
        except (Exception, asyncio.CancelledError) as exc:
            report.status = "error"
            report.reason = "runtime_error"
            report.error = str(exc)
            raise
        finally:
            _write_json(self.trial_paths.verifier_dir / "qualification.json", report)

    async def _qualify(self, report: StepReport) -> VerifierResult:
        if self.step_name is None:
            raise ValueError("Qualification requires a named task step.")
        agent = self.trial_paths.agent_dir
        replay_path = agent / "replay-result.json"
        if not replay_path.is_file():
            raise RuntimeError(f"Replay did not write its result. Inspect {agent}.")
        replay = json.loads(replay_path.read_text())
        report.replay = replay
        if replay["status"] != "passed":
            report.status = "rejected"
            report.reason = replay["reason"]
            if replay["reason"] == "runtime_error":
                raise RuntimeError(replay["error"])
            return VerifierResult(rewards={"qualification": 0})
        if (agent / "exit-code.txt").exists():
            raise RuntimeError(f"The solution failed after replay. Inspect {agent}.")

        suite_path = self.task.paths.step_tests_dir(self.step_name) / "checks.json"
        suite = CheckSuite.model_validate_json(suite_path.read_text())
        artifacts = self.trial_paths.artifacts_dir
        if not self.environment.capabilities.mounted:
            artifacts = self.trial_paths.step_artifacts_dir(self.step_name)
        state = evaluate_state(suite, artifacts)
        report.reason = state["reason"]
        report.checks = state["checks"]
        if report.reason != "passed":
            report.status = "rejected"
            return VerifierResult(rewards={"qualification": 0})

        result = await super().verify()
        details = json.loads(
            (self.trial_paths.verifier_dir / "reward-details.json").read_text()
        )
        scores = [
            score
            for category in {check.category for check in suite.checks}
            for score in _criterion_scores(details[category])
        ]
        by_id = {score.get("id", score["name"]): score for score in scores}
        expected = {check.check_id for check in suite.checks}
        if len(by_id) != len(scores) or set(by_id) != expected:
            raise RuntimeError("RewardKit did not return exactly one result per check.")
        if any(score.get("error") for score in scores):
            raise RuntimeError(
                "RewardKit could not evaluate a check. Inspect reward-details.json."
            )
        report.scores = scores
        passed = all(score["value"] == 1 for score in scores)
        report.status = "accepted" if passed else "rejected"
        report.reason = "passed" if passed else "failed_check"
        return VerifierResult(
            rewards={**(result.rewards or {}), "qualification": int(passed)}
        )


def judge_environment(setup: ModelSetup | None) -> dict[str, str]:
    """Use an explicit OpenAI-compatible endpoint for response checks."""
    if setup is None or setup.provider.provider_type != "openai":
        raise ValueError(
            "Response qualification requires an OpenAI-compatible judge setup."
        )
    provider = setup.provider
    if provider.extra_body or provider.extra_headers:
        raise ValueError(
            "Response qualification does not support custom provider body or headers."
        )
    key = provider.api_key
    if key and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        raise ValueError("The judge API key setting must name an environment variable.")
    if key and not os.environ.get(key):
        raise ValueError(f"Set {key} before qualification.")
    return {
        "REWARDKIT_JUDGE": f"openai/{setup.model.model}",
        "OPENAI_API_BASE": provider.endpoint,
        "OPENAI_BASE_URL": provider.endpoint,
        "OPENAI_API_KEY": "${" + key + "}" if key else "unused",
    }


def _prepare_task(
    row: dict,
    verifier: Verifier,
    directory: Path,
    domain: DomainDefinition,
    wheels: tuple[Path, ...],
) -> Path:
    """Build a private task with all evidence and qualification thresholds."""
    candidate = {name: row[name] for name in ("dataset_task", "tool_state")}
    candidate["verifier"] = {
        "steps": [
            step.model_copy(update={"memory_probes": []}).model_dump(mode="json")
            for step in verifier.steps
        ]
    }
    _write_json(directory / "source/output.json", [candidate])
    [task_path] = convert_records(
        [candidate],
        directory / "harbor",
        dataset_name="qualification/candidates",
        domain=domain,
        wheels=wheels,
    )
    task = Task(task_path)
    source_task = DatasetTask.model_validate(row["dataset_task"])
    verifier_by_id = {step.step_id: step for step in verifier.steps}
    for step, source_step in zip(
        task.config.steps or [], source_task.steps, strict=True
    ):
        verifier_step = verifier_by_id[source_step.step_id]
        step.min_reward = {"qualification": 1.0}
        step.artifacts = [
            ArtifactConfig.model_validate(artifact)
            for artifact in _step_verifier_artifacts(
                source_step, verifier_step, domain.mcp_servers, retain_all=True
            )
        ]
    (task_path / "task.toml").write_text(task.config.model_dump_toml())
    # The private task has qualification settings and is not a publication artifact.
    (directory / "harbor/dataset.toml").unlink()
    return task_path


def _collect_trial_report(
    trial: Trial, result: TrialResult, report: CandidateReport, directory: Path
) -> None:
    """Combine step evidence and preserve the first failure in the report."""
    trial_directory = trial.paths.trial_dir.relative_to(directory)
    report.trial = str(trial_directory / "result.json")
    for index, step_result in enumerate(result.step_results or []):
        step_report = report.steps[index]
        step_report.artifacts = str(trial_directory / "steps" / step_result.step_name)
        path = (
            trial.paths.step_verifier_dir(step_result.step_name) / "qualification.json"
        )
        if path.is_file():
            evidence = StepReport.model_validate_json(path.read_text())
            evidence.step_id = step_report.step_id
            evidence.artifacts = step_report.artifacts
            report.steps[index] = step_report = evidence
        if step_result.exception_info is not None:
            step_report.status = "error"
            step_report.reason = "runtime_error"
            step_report.error = step_result.exception_info.model_dump(mode="json")
        if step_report.status not in {"accepted", "rejected", "error"}:
            step_report.status = "error"
            step_report.reason = "missing_evidence"
    if result.exception_info or any(step.status == "error" for step in report.steps):
        raise RuntimeError(
            f"Harbor could not complete qualification. Inspect {directory}."
        )
    if all(step.status == "accepted" for step in report.steps):
        report.status = "accepted"
        report.reason = "passed"
    elif rejected := next(
        (step for step in report.steps if step.status == "rejected"), None
    ):
        report.status = "rejected"
        report.reason = rejected.reason
    else:
        raise RuntimeError(f"Harbor did not complete the trial. Inspect {directory}.")


async def qualify_candidate(
    row: dict,
    directory: Path,
    *,
    domain: DomainDefinition,
    wheels: tuple[Path, ...],
    harbor_judge_setup: ModelSetup | None,
) -> CandidateReport:
    """Run one isolated Harbor trial. Do not repair or retry a failed plan."""
    report = CandidateReport(
        input_id=row["input_id"],
        task_id=row["dataset_task"]["task_id"],
        status=None,
        reason=None,
        steps=[],
    )
    try:
        try:
            verifier = Verifier.model_validate(row["verifier"])
        except ValidationError as exc:
            report.status = "rejected"
            report.reason = "invalid_candidate"
            report.error = str(exc)
            return report
        report.steps = [
            StepReport(step_id=step.step_id, status="not_run")
            for step in verifier.steps
        ]
        if any(step.oracle is None for step in verifier.steps):
            report.status = "rejected"
            report.reason = "missing_oracle"
            return report
        needs_judge = any(
            isinstance(check, AgentResponseIncludesCheck)
            for step in verifier.steps
            for check in step.checks
        )
        env = judge_environment(harbor_judge_setup) if needs_judge else {}
        try:
            task_path = _prepare_task(row, verifier, directory, domain, wheels)
        except AdapterError as exc:
            report.status = "rejected"
            report.reason = "invalid_candidate"
            report.error = str(exc)
            return report
        trial = await Trial.create(
            TrialConfig(
                task=TaskConfig(path=task_path),
                trial_name=f"replay-{uuid4().hex[:12]}",
                trials_dir=directory,
                agent=AgentConfig(name="oracle"),
                verifier=VerifierConfig(
                    import_path=__name__ + ":QualificationVerifier",
                    env=env,
                ),
            )
        )
        result = await trial.run()
        _collect_trial_report(trial, result, report, directory)
        return report
    except (Exception, asyncio.CancelledError) as exc:
        report.status = "error"
        report.reason = "runtime_error"
        report.error = str(exc)
        raise
    finally:
        _write_json(directory / "report.json", report)
