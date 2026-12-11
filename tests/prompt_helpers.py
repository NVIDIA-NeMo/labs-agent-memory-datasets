# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for prompt data captured by tests."""

import ast
import json
import tokenize
from io import StringIO


def section(prompt: str, title: str) -> str:
    """Return the text under a second-level prompt heading."""
    _, marker, body = f"\n{prompt}".partition(f"\n## {title}\n\n")
    assert marker, f"Missing prompt section: {title}"
    return body.split("\n\n## ", 1)[0].strip()


def json_after(prompt: str, marker: str):
    _, found, body = prompt.partition(marker)
    assert found, f"Missing JSON context: {marker!r}"
    return json.JSONDecoder().raw_decode(body.lstrip())[0]


def user_prompt(request, message_index: int = 0) -> str:
    messages = [message for message in request.messages if message["role"] == "user"]
    return "".join(part["text"] for part in messages[message_index]["content"])


def literal_after(prompt, label):
    """Decode the first Python dictionary or list after an exact prompt label."""
    _, marker, body = prompt.partition(label)
    assert marker, f"Missing literal context: {label!r}"
    body = body.lstrip()
    assert body.startswith(("{", "[")), f"Expected a dictionary or list after {label!r}"
    tokens = []
    depth = 0
    for token in tokenize.generate_tokens(StringIO(body).readline):
        tokens.append(token)
        if token.type != tokenize.OP:
            continue
        if token.string in "([{":
            depth += 1
        elif token.string in ")]}":
            depth -= 1
            if depth == 0:
                return ast.literal_eval(tokenize.untokenize(tokens))
    raise AssertionError(f"Incomplete literal after {label!r}")
