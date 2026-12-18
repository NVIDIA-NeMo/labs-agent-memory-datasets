# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "harbor>=0.24,<0.25",
#   "mcp==1.30.0",
# ]
# ///
"""Replay one verifier-generated oracle through live MCP endpoints and record ATIF."""

import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, TypedDict

from harbor.models.trajectories import (
    Agent,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


class OracleCall(TypedDict):
    server: str
    tool: str
    arguments: dict[str, Any]


class ReplayPlan(TypedDict):
    instruction: str
    servers: dict[str, str]
    calls: list[OracleCall]
    response: str


class ReplayError(RuntimeError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


async def _initialize_server_connection(
    *, stack: AsyncExitStack, url: str
) -> ClientSession:
    read, write, _ = await stack.enter_async_context(streamable_http_client(url=url))
    session = await stack.enter_async_context(
        ClientSession(read_stream=read, write_stream=write)
    )
    await session.initialize()
    return session


async def _call_tool(
    *, session: ClientSession, call: OracleCall, call_id: str, step: Step
) -> None:
    result = await session.call_tool(name=call["tool"], arguments=call["arguments"])
    content = result.model_dump_json(by_alias=True)
    step.observation = Observation(
        results=[ObservationResult(source_call_id=call_id, content=content)]
    )
    if len(content) > 65536:
        raise ReplayError(
            "capacity_limit", "MCP result exceeds the verifier's 64 KiB limit"
        )
    domain_error = (
        isinstance(result.structuredContent, dict)
        and result.structuredContent.get("status") == "error"
    )
    if result.isError or domain_error:
        raise ReplayError("tool_error", f"Oracle MCP call failed: {call['tool']}")


async def replay(*, plan: ReplayPlan, trajectory_path: Path) -> None:
    trajectory = Trajectory(
        agent=Agent(name="oracle", version="1.0"),
        steps=[Step(step_id=1, source="user", message=plan["instruction"])],
    )
    report: dict[str, Any] = {"call_index": None}

    def record_failure(reason: str, error: BaseException) -> None:
        report.update(
            status="failed",
            reason=reason,
            error=str(error),
            error_type=type(error).__name__,
        )

    try:
        try:
            async with asyncio.timeout(120), AsyncExitStack() as stack:
                sessions: dict[str, ClientSession] = {}
                for name in dict.fromkeys(call["server"] for call in plan["calls"]):
                    sessions[name] = await _initialize_server_connection(
                        stack=stack, url=plan["servers"][name]
                    )
                for index, call in enumerate(plan["calls"], start=1):
                    report["call_index"] = index
                    call_id = f"call_{index}"
                    step = Step(
                        step_id=len(trajectory.steps) + 1,
                        source="agent",
                        message="Execute the oracle MCP call.",
                        tool_calls=[
                            ToolCall(
                                tool_call_id=call_id,
                                function_name=call["tool"],
                                arguments=call["arguments"],
                            )
                        ],
                        llm_call_count=0,
                    )
                    trajectory.steps.append(step)
                    await _call_tool(
                        session=sessions[call["server"]],
                        call=call,
                        call_id=call_id,
                        step=step,
                    )
        except BaseExceptionGroup as exc:
            # MCP task groups can wrap a single tool failure.
            error: BaseException = exc
            while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
                error = error.exceptions[0]
            raise error
        trajectory.steps.append(
            Step(
                step_id=len(trajectory.steps) + 1,
                source="agent",
                message=plan["response"],
                llm_call_count=0,
            )
        )
        print(plan["response"])
        report.update(status="passed", reason="passed")
    except ReplayError as exc:
        record_failure(exc.reason, exc)
        raise
    except TimeoutError as exc:
        record_failure("capacity_limit", exc)
        raise
    except BaseException as exc:
        record_failure("runtime_error", exc)
        raise
    finally:
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        trajectory_path.write_text(
            trajectory.model_dump_json(indent=2, exclude_none=True) + "\n",
            encoding="utf-8",
        )
        trajectory_path.with_name("replay-result.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    asyncio.run(
        replay(
            plan=json.loads(Path(__file__).with_name("replay.json").read_text()),
            trajectory_path=Path("/logs/agent/trajectory.json"),
        )
    )
