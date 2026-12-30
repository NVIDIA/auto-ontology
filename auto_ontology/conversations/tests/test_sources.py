# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.conversations.sources`.

The weight of this file is on one property: reading a chat log through the
source interface must produce exactly what calling
:func:`~auto_ontology.conversations.model.turns_from_sessions` produced
before it existed. Every BEAM score was measured through the old call, and
the comparison is only honest while the text reaching the embedder is the
same byte for byte -- a stripped space would change every vector in the
corpus and quietly invalidate the number, without failing anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from auto_ontology.conversations.model import turns_from_sessions
from auto_ontology.conversations.sources import SOURCE_REGISTRY, create_source
from auto_ontology.conversations.sources.slack import (
    parse_messages,
    redact,
    thread_day,
)


def _write(root: Path, conversation_id: str, sessions: list) -> None:
    directory = root / "conversations"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{conversation_id}.json").write_text(
        json.dumps({"conversation_id": conversation_id, "chat": sessions}),
        encoding="utf-8",
    )


#: A transcript with the cases that are not a tidy alternation: a run of
#: consecutive user messages, a date stated once and relied on later, and a
#: second sitting. A format change severe enough to matter shows up in at
#: least one of them.
_SESSIONS = [
    [
        {"role": "user", "content": "deadline?", "time_anchor": "March-15-2024"},
        {"role": "assistant", "content": "March 15."},
        {"role": "user", "content": "and"},
        {"role": "user", "content": "the budget?"},
        {"role": "system", "content": "ignore me"},
        {"role": "assistant", "content": "$40k."},
    ],
    [
        {"role": "user", "content": "still on track?"},
        {"role": "assistant", "content": "yes."},
    ],
]


def test_chat_matches_turns_from_sessions_exactly(tmp_path: Path) -> None:
    _write(tmp_path, "1", _SESSIONS)

    through_source = create_source("chat", tmp_path).get_turns("1")

    assert through_source == turns_from_sessions(_SESSIONS)


def test_a_chat_nested_by_plan_reads_each_batch_as_a_session(tmp_path: Path) -> None:
    def batch(number: int, session: list) -> dict:
        pairs = [session[i : i + 2] for i in range(0, len(session), 2)]
        return {"batch_number": number, "time_anchor": None, "turns": pairs}

    first = [{"role": "user", "content": "a?"}, {"role": "assistant", "content": "A."}]
    nested = [
        {"plan-1": [batch(1, _SESSIONS[0][:2]), batch(2, _SESSIONS[1])], "plan-2": []},
        {"plan-1": [], "plan-2": [batch(1, first)]},
    ]
    _write(tmp_path, "1", nested)

    through_source = create_source("chat", tmp_path).get_turns("1")

    assert through_source == turns_from_sessions(
        [_SESSIONS[0][:2], _SESSIONS[1], first]
    )


def test_read_returns_a_conversation_with_every_turn(tmp_path: Path) -> None:
    _write(tmp_path, "1", _SESSIONS)

    conversation = create_source("chat", tmp_path).read("1")

    assert conversation.conversation_id == "1"
    assert conversation.source == "chat"
    assert len(conversation) == len(turns_from_sessions(_SESSIONS))
    # Numbering runs across sittings, not within them: it is what "the turn
    # after this one" resolves against, and every citation is an index.
    assert [turn.index for turn in conversation.turns] == list(
        range(len(conversation.turns))
    )


def test_lists_conversations_without_reading_them(tmp_path: Path) -> None:
    _write(tmp_path, "2", _SESSIONS)
    _write(tmp_path, "1", _SESSIONS)

    assert create_source("chat", tmp_path).get_conversations() == ["1", "2"]


def test_missing_root_lists_nothing(tmp_path: Path) -> None:
    # An absent export is an empty one. Enumerating is the cheap call callers
    # make to decide whether there is work, and raising would make them guard
    # it before they can ask.
    assert create_source("chat", tmp_path / "absent").get_conversations() == []


@pytest.mark.parametrize("conversation_id", ["../secret", "a/b", "", ".", ".."])
def test_an_id_that_is_not_a_file_name_reads_nothing(
    tmp_path: Path, conversation_id: str
) -> None:
    """Ids arrive as a caller's argument and are interpolated into a path.

    ``../secret`` would read a file beside the export rather than in it, and
    the caller would get its contents back as a transcript.
    """
    _write(tmp_path, "1", _SESSIONS)
    (tmp_path / "secret.json").write_text('{"chat": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="not a file name"):
        create_source("chat", tmp_path).get_turns(conversation_id)


def test_a_file_that_is_not_a_transcript_says_which_file(tmp_path: Path) -> None:
    # A bare KeyError names the key and not the file it was missing from.
    directory = tmp_path / "conversations"
    directory.mkdir(parents=True)
    (directory / "1.json").write_text('{"messages": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="no 'chat' key"):
        create_source("chat", tmp_path).get_turns("1")


def test_unknown_source_names_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown conversation source"):
        create_source("teams", tmp_path)


#: One constructor argument per registered source. Construction reads nothing,
#: so these need not point at anything real.
_CONSTRUCTED_WITH = {
    "app": "sales",
    "chat": ".",
    "slack": ".",
    "slack_live": "channel-sync-id",
}


def test_every_registered_source_reports_its_own_key() -> None:
    # The key and the instance must agree, or a caller logging
    # ``source.source`` reports a format it is not reading.
    assert set(_CONSTRUCTED_WITH) == set(SOURCE_REGISTRY)
    for key, argument in _CONSTRUCTED_WITH.items():
        assert create_source(key, argument).source == key


def _channel(root: Path, name: str, records: list) -> None:
    # Under ``export/``, which the source appends itself: callers pass the
    # revision, the same way a chat caller passes the scale and never names
    # ``conversations/``.
    directory = root / "export" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(
        json.dumps({"collection": name, "records": records}), encoding="utf-8"
    )


def _record(ts: float, text: str, **generated: str) -> dict:
    return {
        "source": {"ts": ts, "thread_link": f"link/{ts}"},
        "text": text,
        "generated": generated,
    }


def test_slack_makes_one_turn_per_thread(tmp_path: Path) -> None:
    _channel(
        tmp_path,
        "qa",
        [
            _record(
                2.0,
                "2025-09-02 16:29:42 Chris Workman: report it again?\n"
                "Reply 2025-09-02 16:31:18 Dmitriy Marshak: no need\n"
                "Reply 2025-09-02 16:32:13 Chris Workman: sounds good",
            ),
            _record(1.0, "2025-09-01 09:00:00 Sunny Thakkar: nobody replied to this"),
        ],
    )

    source = create_source("slack", tmp_path)
    turns = source.get_turns("qa")
    assert source.read("qa").source == "slack"

    # Ordered by the export's timestamp, not by position in the file.
    assert [turn.time_anchor for turn in turns] == [
        "September-01-2025",
        "September-02-2025",
    ]
    # A thread nobody answered is still its own turn. Were it merged into the
    # next one, one person's question would be filed under another's thread.
    assert turns[0].answer == ""
    assert turns[1].question.endswith("Chris Workman: report it again?")
    assert turns[1].answer.count("\n") == 1


def test_slack_dates_a_thread_from_its_earliest_message(tmp_path: Path) -> None:
    # The export leads with the message it chose as the root, which is not
    # always the first one sent -- true of 575 threads in one export. Dating
    # from the root files the thread under a day it did not happen on.
    _channel(
        tmp_path,
        "qa",
        [
            _record(
                1.0,
                "2025-09-03 08:00:00 Chris Workman: root, stamped later\n"
                "Reply 2025-09-02 17:00:00 Dmitriy Marshak: sent the day before",
            )
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("qa")

    assert turns[0].time_anchor == "September-02-2025"


def test_slack_keeps_a_day_in_one_session_when_a_thread_began_earlier(
    tmp_path: Path,
) -> None:
    # The middle root is ordered between two of Sep 2's by its ts, but a reply
    # dates it to Sep 1. Ordering by the root would split Sep 2 in two.
    _channel(
        tmp_path,
        "qa",
        [
            _record(1.0, "2025-09-02 09:00:00 Chris Workman: first"),
            _record(
                2.0,
                "2025-09-02 10:00:00 Sunny Thakkar: root, stamped later\n"
                "Reply 2025-09-01 17:00:00 Dmitriy Marshak: sent the day before",
            ),
            _record(3.0, "2025-09-02 11:00:00 Chris Workman: third"),
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("qa")

    assert [(t.session_index, t.time_anchor) for t in turns] == [
        (0, "September-01-2025"),
        (1, "September-02-2025"),
        (1, "September-02-2025"),
    ]
    assert [t.question.split(": ", 1)[1] for t in turns[1:]] == ["first", "third"]


def test_slack_keeps_a_pasted_log_line_in_its_message() -> None:
    messages = parse_messages(
        "2025-09-02 10:00:00 Chris Workman: crashes on load\n"
        "2025-08-30 09:59:58 [main] ERROR c.f.Foo: boom\n"
        "2025-08-30 09:59:58 [1,905ms] [Error] [omni.usd._impl.utils] Traceback: x"
    )

    assert [m.author for m in messages] == ["Chris Workman"]
    assert "[main] ERROR c.f.Foo: boom" in messages[0].body
    assert thread_day(messages) == "2025-09-02"


def test_slack_warns_about_text_before_the_first_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        messages = parse_messages("stray line\n2025-09-02 10:00:00 Chris Workman: hi")

    assert [m.body for m in messages] == ["hi"]
    assert "before a thread's first message" in caplog.text


def test_slack_attaches_continuation_lines_to_the_message_above(tmp_path: Path) -> None:
    # Half the export's lines do not start a message. Split out on their own
    # they become speakerless fragments of somebody else's update.
    _channel(
        tmp_path,
        "standup",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Sunny Thakkar: today\n- fixed a crash\n- reviewed",
            )
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("standup")

    assert "- fixed a crash" in turns[0].question
    assert "- reviewed" in turns[0].question


def test_slack_recovers_a_workflow_author_and_drops_the_reminder(
    tmp_path: Path,
) -> None:
    _channel(
        tmp_path,
        "standup",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Unknown User: :update: Jason Howard\nshipped it",
            ),
            _record(
                2.0,
                "2025-09-02 09:05:00 Unknown User: Please post your daily update",
            ),
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("standup")

    # The app's own prompt is nobody's words and says the same thing daily.
    assert len(turns) == 1
    assert "Jason Howard" in turns[0].question
    # The form's first line is the name, so repeating it would open the turn
    # with its own author.
    assert ":update:" not in turns[0].question


def test_slack_recovers_a_workflow_author_in_a_reply(tmp_path: Path) -> None:
    _channel(
        tmp_path,
        "standup",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Unknown User: :update: Alice Smith\nshipped it\n"
                "Reply 2025-09-02 09:05:00 Unknown User: :update: Bob Jones\nreviewing",
            ),
            _record(
                2.0,
                "2025-09-03 09:00:00 Chris Workman: status?\n"
                "Reply 2025-09-03 09:05:00 Unknown User: :update: Bob Jones\ndone",
            ),
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("standup")

    assert turns[0].question == "2025-09-02 09:00:00 Alice Smith: shipped it"
    assert turns[0].answer == "Reply 2025-09-02 09:05:00 Bob Jones: reviewing"
    assert turns[1].answer == "Reply 2025-09-03 09:05:00 Bob Jones: done"


def test_slack_redacts_a_credential_in_a_recovered_author(tmp_path: Path) -> None:
    _channel(
        tmp_path,
        "standup",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Unknown User: :update: Alice token=ci123456\nhi",
            )
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("standup")

    assert turns[0].question == "2025-09-02 09:00:00 Alice token=[REDACTED]: hi"


def test_slack_keeps_the_replies_to_a_reminder(tmp_path: Path) -> None:
    _channel(
        tmp_path,
        "standup",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Unknown User: Please post your daily update\n"
                "Reply 2025-09-02 09:10:00 Sunny Thakkar: retested REMIX-4720\n"
                "Reply 2025-09-02 09:12:00 Lindsay Lutz: on the 1.3 test plan",
            )
        ],
    )

    (turn,) = create_source("slack", tmp_path).get_turns("standup")

    assert "daily update" not in turn.question + turn.answer
    # The first reply now opens the thread, so it reads as a message, not a reply.
    assert turn.question == "2025-09-02 09:10:00 Sunny Thakkar: retested REMIX-4720"
    assert turn.answer.startswith("Reply 2025-09-02 09:12:00 Lindsay Lutz")


def test_slack_redacts_a_disclosed_credential(tmp_path: Path) -> None:
    _channel(
        tmp_path,
        "qa",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Chris Workman: the branch password is hunter2swordfish",
            )
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("qa")

    assert "hunter2swordfish" not in turns[0].question
    assert "[REDACTED]" in turns[0].question


def test_slack_redacts_a_branch_access_code(tmp_path: Path) -> None:
    # A build post names the branch on one line and its access code on the
    # next, with no word like "password" anywhere near it.
    _channel(
        tmp_path,
        "qa",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Chris Workman: please test this build\n"
                "Branch: nvidia_qa\n"
                "Code: qZx81kLmPw\n"
                "Reply 2025-09-02 09:01:00 Sunny Thakkar: the beta code is a7Bq9zLm",
            )
        ],
    )

    turn = create_source("slack", tmp_path).get_turns("qa")[0]

    assert "qZx81kLmPw" not in turn.question
    assert "a7Bq9zLm" not in turn.answer
    # The branch name is how people refer to the build, not a secret.
    assert "Branch: nvidia_qa" in turn.question


def test_slack_keeps_code_mentioned_in_a_sentence(tmp_path: Path) -> None:
    # "code" is everywhere in an engineering channel; only a line that is
    # nothing but a ``Code:`` label and one token is taken as a secret.
    _channel(
        tmp_path,
        "qa",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Chris Workman: the code: rtx_asset_replacer.cpp "
                "still drops the secret variants",
            )
        ],
    )

    turn = create_source("slack", tmp_path).get_turns("qa")[0]

    assert "rtx_asset_replacer.cpp" in turn.question


def test_slack_leaves_an_emoji_shortcode_alone(tmp_path: Path) -> None:
    # ``still need the token :pensive:`` has the exact shape of a disclosure.
    # A value ending in a colon is a shortcode, not a secret.
    _channel(
        tmp_path,
        "qa",
        [
            _record(
                1.0, "2025-09-02 09:00:00 Chris Workman: still need the token :pensive:"
            )
        ],
    )

    turns = create_source("slack", tmp_path).get_turns("qa")

    assert "[REDACTED]" not in turns[0].question


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password is 1234", "password is [REDACTED]"),
        ("Code: 5678", "Code: [REDACTED]"),
        (
            "see https://ci.example/run?token=abcd",
            "see https://ci.example/run?token=[REDACTED]",
        ),
        ("Token=70504", "Token=[REDACTED]"),
        ("password is 123456 is valid", "password is [REDACTED] is valid"),
        ("password for reminder is 123456", "password for reminder is [REDACTED]"),
        ("password is: 123456", "password is: [REDACTED]"),
        ("password are: 123456", "password are: [REDACTED]"),
        ("password is = 123456", "password is = [REDACTED]"),
        ("password: abc,def123", "password: [REDACTED]"),
        ("password is `p@ss;w0rd`", "password is [REDACTED]"),
        ("password: abc123;token: def456", "password: [REDACTED];token: [REDACTED]"),
        ("token: hunter2: ok", "token: [REDACTED] ok"),
        ("password: ;tokenABC123", "password: [REDACTED]"),
        ("password: abc,tokens", "password: [REDACTED]"),
        ("password: ;token:required", "password: ;token:[REDACTED]"),
        ("password: ;token: 123456", "password: ;token: [REDACTED]"),
        ('{"token": "abc123def456"}', '{"token": [REDACTED]'),
        ("{'password': 'hunter22'}", "{'password': [REDACTED]"),
        ('{"api_key":"sk-12345678", "x": 1}', '{"api_key":[REDACTED] "x": 1}'),
        ("password: abc123;token:required", "password: [REDACTED];token:[REDACTED]"),
    ],
)
def test_slack_redacts_a_short_credential(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "the password is here",
        "the password is here, ok",
        'the "password" is required.',
        "password is required.",
        "new token :+1: thanks",
        "token count issues",
        "Code: TBD",
    ],
)
def test_slack_leaves_a_short_word_after_a_label_alone(text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("token: " + "A1" * 60, "token: [REDACTED]"),
        (
            "see https://ci.example/run?token=" + "b2" * 60,
            "see https://ci.example/run?token=[REDACTED]",
        ),
        ("Code: " + "x9" * 50, "Code: [REDACTED]"),
    ],
)
def test_slack_redacts_a_long_credential_whole(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "link",
    [
        "https://nvidia.zoom.us/j/91234567890?pwd=abcDEF123",
        "https://meet.google.com/abc-defg-hij",
        "https://teams.microsoft.com/l/meetup-join/19%3ameeting_abc%40thread.v2/0",
        "https://nvidia.webex.com/meet/jdoe",
    ],
)
def test_slack_redacts_a_meeting_link(link: str) -> None:
    assert redact(f"join <{link}> at 10") == "join <[REDACTED]> at 10"
    bare = link.split("://", 1)[1]
    assert redact(f"join <{link}|{bare}> at 10") == "join <[REDACTED]> at 10"


@pytest.mark.parametrize(
    "link",
    [
        "https://jirasw.nvidia.com/browse/REMIX-4720",
        "https://gitlab-master.nvidia.com/remix/runtime/-/merge_requests/12",
        "https://meet.google.com/",
    ],
)
def test_slack_leaves_other_links_alone(link: str) -> None:
    assert redact(f"see {link}") == f"see {link}"


def test_slack_metadata_has_one_row_per_turn(tmp_path: Path) -> None:
    _channel(
        tmp_path,
        "qa",
        [
            _record(
                1.0,
                "2025-09-02 09:00:00 Chris Workman: root\nReply 2025-09-02 09:01:00 Sunny Thakkar: yes",
                thread_title="A title",
            )
        ],
    )

    source = create_source("slack", tmp_path)
    metadata = source.thread_metadata("qa")

    assert len(metadata) == len(source.get_turns("qa"))
    assert metadata[0]["author"] == "Chris Workman"
    assert metadata[0]["reply_count"] == 1
    # The export's own summaries stay out of the turn text: they are another
    # pipeline's model output, and a graph built on them recalls claims nobody
    # made.
    assert metadata[0]["thread_title"] == "A title"
    assert "A title" not in source.get_turns("qa")[0].question


@pytest.mark.parametrize("conversation_id", ["../secret", "a/b", "", ".", ".."])
def test_a_slack_id_that_is_not_a_file_name_reads_nothing(
    tmp_path: Path, conversation_id: str
) -> None:
    _channel(tmp_path, "qa", [_record(1.0, "2025-09-02 09:00:00 A: hi")])

    with pytest.raises(ValueError, match="not a file name"):
        create_source("slack", tmp_path).get_turns(conversation_id)
