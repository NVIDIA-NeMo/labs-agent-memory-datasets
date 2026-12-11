# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test cases for test-patching.yaml, checked by semgrep --test."""

import os
import sys
import pytest
import pytest as pt
from unittest.mock import Mock, patch as replace
import unittest.mock as mocks


def patches(monkeypatch, mocker, service, fake):
    # ruleid: test-implementation-patch
    monkeypatch.setattr(service, "send", fake)
    # ruleid: test-implementation-patch
    monkeypatch.delattr(service, "send")
    # ruleid: test-implementation-patch
    monkeypatch.setitem(sys.modules, "sdk", fake)
    # ruleid: test-implementation-patch
    monkeypatch.delitem(sys.modules, "sdk")
    # ruleid: test-implementation-patch
    with replace("service.send", autospec=True):
        pass
    # ruleid: test-implementation-patch
    with mocks.patch.object(service, "send", fake):
        pass
    # ruleid: test-implementation-patch
    with mocks.patch.dict(os.environ, {"TOKEN": "test"}):
        pass
    # ruleid: test-implementation-patch
    mocker.patch("service.send")
    # ruleid: test-implementation-patch
    mocker.patch.object(service, "send")
    # ruleid: test-implementation-patch
    mocker.patch.dict(os.environ, {})
    with pt.MonkeyPatch.context() as mp:
        # ruleid: test-implementation-patch
        mp.setattr(service, "send", fake)
        # ruleid: unit-test-environment-change
        mp.setenv("TOKEN", "test")
    mp = pytest.MonkeyPatch()
    # ruleid: test-implementation-patch
    mp.setattr(service, "send", fake)
    # ruleid: unit-test-environment-change
    mp.chdir("/tmp")
    # ruleid: unit-test-environment-change
    monkeypatch.setenv("TOKEN", "test")
    # ruleid: unit-test-environment-change
    monkeypatch.delenv("TOKEN")
    # ruleid: unit-test-environment-change
    monkeypatch.syspath_prepend("/tmp")
    # ok: test-implementation-patch, unit-test-environment-change
    client = Mock(spec=service)
    # ok: test-implementation-patch, unit-test-environment-change
    service(client=client)


def typed(mp: pytest.MonkeyPatch, service, fake):
    # ruleid: test-implementation-patch
    mp.setattr(service, "send", fake)
    # ruleid: unit-test-environment-change
    mp.delenv("TOKEN")


def assignments(fake, values):
    # ruleid: test-implementation-patch
    sys.modules["sdk"] = fake
    # ruleid: test-implementation-patch
    os.environ["TOKEN"] = "test"
    # ok: test-implementation-patch
    value = os.environ["TOKEN"]
    # ok: test-implementation-patch
    values[os.environ["TOKEN"]] = value
    # ok: test-implementation-patch
    sys.modules["sdk"].attribute = fake
