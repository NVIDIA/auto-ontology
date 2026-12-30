# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tools an episode calls, and how it may answer: with SQL, with a KumoRFM
prediction, or either."""

from __future__ import annotations

from enum import StrEnum

from auto_ontology.infra import feature_flags


class ToolName(StrEnum):
    RETRIEVE = "retrieve"
    READ_TURN = "read_turn"
    RUN_SQL = "run_sql"
    SUBMIT = "submit"
    PREDICT = "predict"
    GREP = "grep"
    ASK_USER = "ask_user"
    CLARIFY_JOIN = "clarify_join_role"
    SUBJECTS = "list_subjects"
    OUTLINE = "outline_conversations"
    NOTES = "read_session_notes"


ANSWERING_TOOLS = frozenset({ToolName.SUBMIT, ToolName.PREDICT, ToolName.CLARIFY_JOIN})


class EpisodeMode(StrEnum):
    SQL = "sql"
    PREDICT = "predict"
    AUTO = "auto"


def episode_mode(prediction_override: bool | None) -> EpisodeMode:
    """``True`` forces a prediction, ``False`` forbids one, and ``None`` offers
    both when the ``kumo_prediction_enabled`` flag is on.

    The flag does not check that Kumo is configured: ``KUMO_RFM_API_URL`` must
    name a Universal TFM NIM serving the ``kumo-relational`` model, or a
    prediction fails when it is attempted.
    """
    if prediction_override is True:
        return EpisodeMode.PREDICT
    if prediction_override is None and feature_flags.is_flag_enabled(
        "kumo_prediction_enabled"
    ):
        return EpisodeMode.AUTO
    return EpisodeMode.SQL
