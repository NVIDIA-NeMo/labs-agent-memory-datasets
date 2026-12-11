# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print generated candidates and quality-gate analysis from a workflow run."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import pandas as pd
import typer

DEFAULT_STAGE = "scenario-generation"
CONTENT_COLUMNS = (
    "scenario_description",
    "blueprint",
    "dataset_task",
    "tool_state",
)
REJECTION_REASON_COLUMN = "candidate_rejection_reason"
REJECTION_DETAIL_COLUMN = "candidate_rejection_detail"
REJECTION_CRITERIA_COLUMN = "candidate_rejection_criteria"

Partition = Literal["rejected", "accepted", "evaluated"]

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "Inspect accepted, rejected, or pre-filter candidates from one "
        "generation quality-gate stage."
    ),
)


def _resolve_stage_path(run_path: Path, stage_name: str) -> Path:
    run_path = run_path.expanduser().resolve()
    if not run_path.is_dir():
        raise ValueError(f"Run path is not a directory: {run_path}")
    if run_path.name.endswith(f"-{stage_name}"):
        return run_path

    matches = sorted(run_path.glob(f"stage-*-{stage_name}"))
    if len(matches) == 1:
        return matches[0]
    available = sorted(path.name for path in run_path.glob("stage-*") if path.is_dir())
    if not matches:
        choices = ", ".join(available) or "(none)"
        raise ValueError(
            f"No stage named {stage_name!r} under {run_path}. "
            f"Available stage directories: {choices}"
        )
    raise ValueError(
        f"Multiple stage directories matched {stage_name!r}: "
        f"{', '.join(path.name for path in matches)}"
    )


def _partition_path(stage_path: Path, partition: str) -> Path:
    if partition == "evaluated":
        path = stage_path / "parquet-files"
    else:
        path = stage_path / "filter" / f"{partition}.parquet"
    if not path.exists():
        raise ValueError(f"Gate artifact does not exist: {path}")
    return path


def _read_optional_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def _normalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if hasattr(value, "tolist"):
        return _normalize(value.tolist())
    if pd.api.types.is_scalar(value):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(value, "item"):
            return value.item()
    return value


def _pretty(value: Any) -> str:
    return json.dumps(_normalize(value), indent=2, sort_keys=True, default=str)


def _print_header(title: str) -> None:
    print(f"\n{title}\n{'=' * len(title)}")


def _print_run_summary(run_path: Path, stage_name: str) -> None:
    yield_summary = _read_optional_json(run_path / "yield-summary.json")
    if not isinstance(yield_summary, Mapping):
        return
    matching_stages = [
        stage
        for stage in yield_summary.get("stages", [])
        if isinstance(stage, Mapping) and stage.get("stage") == stage_name
    ]
    if matching_stages:
        _print_header("Stage yield")
        print(_pretty(matching_stages[0]))


def _print_filter_summary(stage_path: Path) -> None:
    summary = _read_optional_json(stage_path / "filter" / "summary.json")
    if summary is not None:
        _print_header("Filter summary")
        print(_pretty(summary))


def _score_label(score: Any) -> str:
    try:
        return "PASS" if float(score) >= 1.0 else "FAIL"
    except (TypeError, ValueError):
        return "UNKNOWN"


def _print_quality(column_name: str, quality: Mapping[str, Any]) -> None:
    _print_header(f"Judge analysis: {column_name}")
    for criterion, raw_evaluation in quality.items():
        evaluation = _normalize(raw_evaluation)
        if not isinstance(evaluation, Mapping):
            print(f"\n{criterion}: {_pretty(evaluation)}")
            continue
        score = evaluation.get("score")
        print(f"\n{criterion}: {_score_label(score)} (score={score})")
        reasoning = evaluation.get("reasoning")
        if reasoning:
            print(str(reasoning))


def _quality_columns(row: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    columns = {}
    for column_name, value in row.items():
        if not isinstance(value, Mapping):
            continue
        if any(
            isinstance(evaluation, Mapping)
            and ("score" in evaluation or "reasoning" in evaluation)
            for evaluation in value.values()
        ):
            columns[column_name] = value
    return columns


def _print_rejection(row: Mapping[str, Any]) -> None:
    reason = _normalize(row.get(REJECTION_REASON_COLUMN))
    detail = _normalize(row.get(REJECTION_DETAIL_COLUMN))
    criteria = _normalize(row.get(REJECTION_CRITERIA_COLUMN))
    if not any(value is not None for value in (reason, detail, criteria)):
        return

    _print_header("Rejection metadata")
    if reason is not None:
        print(f"Reasons: {reason}")
    if detail is not None:
        print(f"Details: {detail}")
    if isinstance(criteria, str):
        try:
            criteria = json.loads(criteria)
        except json.JSONDecodeError:
            pass
    if criteria is not None:
        print("Failed criteria:")
        print(_pretty(criteria))


def _print_candidate(
    row: Mapping[str, Any],
    *,
    index: int,
    total: int,
    show_trace: bool,
    show_all_fields: bool,
) -> None:
    title = f"Candidate {index} of {total}"
    print(f"\n\n{'#' * len(title)}\n{title}\n{'#' * len(title)}")

    for column_name in CONTENT_COLUMNS:
        if column_name in row:
            _print_header(column_name.replace("_", " ").title())
            value = _normalize(row[column_name])
            print(value if isinstance(value, str) else _pretty(value))
    for column_name, quality in _quality_columns(row).items():
        _print_quality(column_name, quality)
    _print_rejection(row)

    if show_trace:
        trace_fields = {
            key: value for key, value in row.items() if "trace" in key.lower()
        }
        if trace_fields:
            _print_header("Trace fields")
            print(_pretty(trace_fields))
    if show_all_fields:
        _print_header("Complete row")
        print(_pretty(row))


@app.command()
def main(
    run_path: Annotated[
        Path,
        typer.Argument(
            help=(
                "Generation run directory, such as artifacts/scenario-gate-inspection."
            ),
        ),
    ],
    stage: Annotated[
        str,
        typer.Option(
            "--stage", help=f"Stage name to inspect (default: {DEFAULT_STAGE})."
        ),
    ] = DEFAULT_STAGE,
    partition: Annotated[
        Partition,
        typer.Option(
            "--partition",
            help="Candidate partition to display (default: rejected).",
        ),
    ] = "rejected",
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            min=0,
            help="Maximum candidates to display; use 0 for all (default: 20).",
        ),
    ] = 20,
    show_trace: Annotated[
        bool,
        typer.Option(
            "--show-trace", help="Print any row fields whose names contain 'trace'."
        ),
    ] = False,
    show_all_fields: Annotated[
        bool,
        typer.Option(
            "--show-all-fields",
            help="Print the complete normalized row after the focused view.",
        ),
    ] = False,
) -> None:
    try:
        stage_path = _resolve_stage_path(run_path, stage)
        data_path = _partition_path(stage_path, partition)
        frame = pd.read_parquet(data_path)
    except (OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    run_path = stage_path.parent
    print(f"Run: {run_path}")
    print(f"Stage: {stage_path.name}")
    print(f"Partition: {partition} ({len(frame)} candidate(s))")
    _print_run_summary(run_path, stage)
    _print_filter_summary(stage_path)

    rows = cast(list[dict[str, Any]], frame.to_dict(orient="records"))
    selected = rows if limit == 0 else rows[:limit]
    for index, row in enumerate(selected, start=1):
        _print_candidate(
            row,
            index=index,
            total=len(rows),
            show_trace=show_trace,
            show_all_fields=show_all_fields,
        )
    if len(selected) < len(rows):
        print(f"\nShowing {len(selected)} of {len(rows)} candidates.")


if __name__ == "__main__":
    app()
