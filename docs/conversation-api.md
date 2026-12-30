<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Conversation API

Clients ask questions through the authenticated Next.js gateway:

```text
POST /api/chat/completions
```

Authenticate with a session cookie or an API token (see
[authentication.md](./authentication.md)). The request and response schemas are
in [`openapi/auto-ontology-api.json`](./openapi/auto-ontology-api.json).

## Response stream

The response is a server-sent event stream. Each event's `data:` line holds one
JSON object, and the stream ends with `data: [DONE]`, a final line that isn't
JSON.

| `type`   | Carries |
| -------- | ------- |
| `step`   | An agent step starting or ending (`node`, `phase`, and `thought` on end), for showing progress. |
| `sql`    | A query that passed validation and is about to run. |
| `result` | The final `answer`: `response` (prose), `sql_code`, `sql_response_from_db` (rows), `thoughts` (step trace). |
| `charts` | A chart or table for the result (`content`, `sql_response`). Sent after `result` when the query ran and the request includes a `conversation_id`. |
| `error`  | A `message` describing why the run failed. When the run reached its [deadline](#deadlines), also `code` and `deadline_s`. |

A run makes many sequential model calls and typically takes tens of seconds, so
read the stream as it arrives:

```python
import json
import os

import requests

response = requests.post(
    "https://auto-ontology.example.com/api/chat/completions",
    headers={"x-api-key": os.environ["AUTO_ONTOLOGY_API_TOKEN"]},
    json={"question": "How many orders shipped last week?"},
    stream=True,
    timeout=900,
)
response.raise_for_status()

for line in response.iter_lines(decode_unicode=True):
    if not line or not line.startswith("data:"):
        continue
    payload = line.removeprefix("data:").strip()
    if payload == "[DONE]":
        break
    event = json.loads(payload)
    if event["type"] == "step":
        print("…", event.get("node"), event.get("phase"))
    elif event["type"] == "result":
        answer = event["answer"]
        print(answer["response"])
        print(answer["sql_code"])
    elif event["type"] == "error":
        raise RuntimeError(event["message"])
```

The MCP server's `ask_question` tool wraps this same call and returns the
answer, SQL, and rows as separate fields; see [mcp.md](./mcp.md).

## Deadlines

Send `deadline_s` to limit how long the server spends on one question. It is a
number of seconds, greater than 0 and at most 3600. Any other value returns
`422`. If you omit it or send `null`, the run has no overall limit.

Deadlines are supported for calls to this API and to the MCP server. If you run
the agent inside your own process instead, nothing can stop it safely, so no
deadline applies.

```json
{
  "question": "How many orders shipped last week?",
  "deadline_s": 60
}
```

If the deadline passes first, the stream ends with one `error` event and then
`[DONE]`. No partial result is sent as an answer. Check `code` to tell a deadline
from other failures:

```json
{
  "type": "error",
  "code": "deadline_exceeded",
  "message": "Agent failed: ...",
  "deadline_s": 60
}
```

At the deadline:

- **The run stops.** No new model call, retry wait, or SQL statement starts. The
  server kills the process working on the question within about 2 seconds of
  sending the event.
- **SQL stops at about the deadline.** Each statement is capped at the time
  remaining. Most databases enforce the cap themselves. With some connectors, such
  as HeavyDB and Kyuubi, Auto-Ontology has to send the cancel, and it uses those
  2 seconds to do so. If the cancel cannot be delivered in that time, or the
  database ignores it, the query keeps running. A connector that rounds timeouts
  to whole seconds can overrun by about 1 second.
- **A connector without timeout support cannot be capped or cancelled.** All
  built-in connectors support it. With one that does not, the run still stops, but
  the database may keep working on the query.
- **A model call in progress is disconnected.** The provider may still finish it
  and bill for it. The call that writes a chart or a table title is the exception:
  it is left to finish, and its result is dropped.
- **A turn that cannot be saved is skipped.** If Auto-Ontology's own database is
  stuck, the stream waits for it only until the deadline, or for a second or two
  after it. The turn is then missing from the conversation's history.

After a timeout, the conversation takes the next question at once. That question
may first wait for a new worker process to start, which counts against its own
deadline.

The `error` event usually arrives within a second after the deadline. It can also
arrive early, when a failed model call or prediction needs a retry that would not
fit in the time left.

An answer that is ready in time is always delivered. If no time is left to draw
its chart, the `charts` event carries the plain table instead.

The deadline is separate from two other limits:

| Limit | Covers | Set by |
| ----- | ------ | ------ |
| `deadline_s` | The whole question, on the server. | The caller, for each request. |
| SQL query timeout | One SQL statement. A run can issue several, and the agent can recover when one times out. | An admin, under **Settings → Management**. |
| Client timeout | How long the client waits. The run continues after the client disconnects. | The client. |

Keep a client-side timeout as well, because an older server ignores `deadline_s`
without an error. Make it longer than the deadline, so that the
`deadline_exceeded` event arrives before the client gives up. Measure the total
time: the server sends `: ping` comments while it works, so a read timeout such
as `timeout=900` above does not limit a run that has started streaming.

## Conversations

`conversation_id` is optional:

- Omit it for a stateless, one-shot request.
- Send a client-generated UUID to start or continue a conversation, and reuse it
  for every turn in the thread.
- Wait for `[DONE]` before sending the next turn. An overlapping request on the
  same conversation returns `409 Conversation in progress`.

```json
{
  "question": "What about last month?",
  "conversation_id": "d61d8aa3-d496-4fa7-97ce-4f831c162e7f"
}
```

For a conversational turn, the backend loads up to the five most recent
completed turns (capped at 12,000 characters) and rewrites a contextual
follow-up such as "What about August?" into a standalone question before
running the text-to-SQL agent. Independent questions pass through unchanged.
Only prior questions, answers, and SQL feed that rewrite; agent thoughts, chart
payloads, errors, and raw result rows stay out of it.

Conversation history belongs to the authenticated user. An API-created
conversation opens in the UI at `/chat?focus=<conversation_id>` for the user who
owns it. The web UI manages its own conversation IDs.

## Trust boundary

Call the Next.js gateway (`APP_URL`, port 3000 in Docker Compose). It resolves
the user and forwards an internal `x-auto-ontology-user-id` header to FastAPI
(port 3001). FastAPI accepts requests only from the gateway, so do not call it
directly, and keep port 3001 on a private network. A request without
`conversation_id` stays stateless; one with `conversation_id` requires an
authenticated user.
