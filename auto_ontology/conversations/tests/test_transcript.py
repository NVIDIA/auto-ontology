# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.conversations.transcript import has_transcript_shape, is_transcript

ASKED = {"role": "user", "content": "How long are invoices kept?"}


@pytest.mark.parametrize(
    "payload",
    [
        {"chat": [[ASKED], []]},
        {"messages": [ASKED]},
        [{"role": "system", "content": "Be brief."}, ASKED],
        [{"role": " Human ", "content": ""}],
    ],
)
def test_a_transcript_is_recognised(payload) -> None:
    assert is_transcript(payload)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "user",
        42,
        {},
        [],
        {"chat": "enabled"},
        {"chat": [ASKED]},
        {"chat": {}, "messages": [ASKED]},
        {"messages": {"role": "user", "content": "x"}},
        [ASKED, {"role": "user"}],
        [{"name": "Ada", "role": "user"}],
    ],
)
def test_other_json_is_not(payload) -> None:
    assert not is_transcript(payload)


@pytest.mark.parametrize("role", ["system", "admin", None, ["user"]])
def test_the_shape_alone_is_not_enough(role) -> None:
    payload = [{"role": role, "content": "x"}]
    assert has_transcript_shape(payload)
    assert not is_transcript(payload)
