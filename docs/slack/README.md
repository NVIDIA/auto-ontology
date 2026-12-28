<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Slack connector

Auto Ontology can read chosen Slack channels directly through the Slack Web API
and learn from their threads, with no export file and no intermediate service.
Every chosen channel becomes one conversation in a single shared memory called
`slack`. While **Learn from Slack Channels** is on, chat searches that memory
beside whichever database is selected, and recalls a channel only for the
channel's own members.

## Find the workspace

The Slack settings (Settings → Configurations, under **Learn from Slack
Channels**) ask for the workspace the token is for, and refuse a token for any
other. Enter either of these:

- **Its address**, `your-workspace.slack.com`. In the Slack app, click the
  workspace name at the top left; the address is shown under it. (Entering
  just `your-workspace`, or the full `https://` address, works too.)
- **Its team id**, which starts with `T`. Open Slack in a browser: the address
  is `https://app.slack.com/client/T0123ABCD/…`, and `T0123ABCD` is the id.

On Enterprise Grid, use the workspace the app is installed in, not the
organization's `*.enterprise.slack.com` address: the app is installed per
workspace.

## Get the Bot User OAuth Token (`xoxb-…`)

The token belongs to a Slack app that you create once per workspace. You need
permission to install apps in the workspace; on Enterprise Grid, or where app
installs need approval, an admin must approve it.

1. Open <https://api.slack.com/apps> and sign in to the workspace.
2. Click **Create New App** → **From a manifest**, pick the workspace, and paste
   the contents of [`app-manifest.yaml`](app-manifest.yaml). Review the summary
   and click **Create**.

   The manifest gives the app a bot user and these read-only scopes:
   `channels:read`, `channels:history`, `groups:read`, `groups:history`,
   `users:read` and `users:read.email`. The last one matches a channel's members
   to Auto Ontology users by email (see [Who gets a channel recalled](#who-gets-a-channel-recalled)).
   It has no write scopes and no `im:`/`mpim:` scopes, so it can't
   post or read direct messages.

   _Without the manifest:_ choose **From scratch**, then open **OAuth &
   Permissions** → **Scopes** → **Bot Token Scopes**, add the six scopes above,
   and add a bot user under **App Home**.

3. Open **Install App** (or **OAuth & Permissions**) in the sidebar and click
   **Install to Workspace**, then **Allow**. If installs need approval, click
   **Request to Install** and wait for an admin.
4. After the install, **OAuth & Permissions** shows **Bot User OAuth Token**
   beginning with `xoxb-`. Click **Copy**.
5. Paste it into the Slack settings in Auto Ontology, with the workspace (step
   4 below).

Notes:

- Use the **Bot** token (`xoxb-`). A User OAuth Token (`xoxp-`) or an app-level
  token (`xapp-`) is refused.
- Treat the token like a password; anyone who has it can read every channel the
  bot is in. If it leaks, click **Revoke Tokens** (or reinstall the app) in
  Slack. A connected workspace keeps the token it was connected with, so to use
  the new one click **Disconnect**, then connect again with it and turn its
  channels back on. Disconnecting removes everything the channels taught; it
  is learned again from Slack on the next syncs, back as far as the first sync
  reads (30 days).
- If you change the scopes later, reinstall the app so the token picks them up.
  An app created before `users:read.email` was in the manifest needs it added
  and the app reinstalled: until then every channel fails with
  _Slack rejected the token: missing_scope (needs users:read.email)_.

## Set up

1. Note the workspace (see [Find the workspace](#find-the-workspace)), then
   create the Slack app in it and get its bot token (see
   [Get the Bot User OAuth Token](#get-the-bot-user-oauth-token-xoxb-)).
2. In Slack, `/invite @Auto Ontology Listener` in every channel to learn from. A bot reads
   only where it was invited; a private channel is invisible until then.
3. Under Settings → Configurations → Conversation Memory, turn on
   **Conversation Memory** and then **Learn from Slack Channels** (feature flag
   `slack_conversation_enabled`, off by default). The Slack settings appear
   under the toggle while both are on. Turning either off stops the sync and
   recalls no Slack memory, whichever database chat searches.
4. Enter the **Workspace** (its address, `your-workspace.slack.com`, or its
   team id `T…`), paste the **Bot token**, and click **Connect**. The info (i)
   icon beside each field shows how to find it. Slack says which workspace the token
   belongs to, and a token for any other workspace is refused. The token is
   stored in Vault (`slack-<workspace>`, e.g. `slack-your-workspace`). The
   token is set only here (or `POST /api/slack/connections`); there is no
   environment variable for it. Without Vault it is kept unencrypted in the
   database instead, with a warning in the log and on the connection in the
   Slack settings; once Vault is configured it moves there the next time it is
   read.
5. **Choose channels**. Each is learned into the shared `slack` memory; there is
   no database to pick.

## How it syncs

The ingestion service runs a pass every 30 minutes (and on **Sync now**). The
first pass reads the last 30 days (or from **since** on
`POST /api/slack/sync`); later passes re-read a trailing 7 days, because Slack
lists threads by their first message and a reply can land on an old one. On a
channel synced before, **since** only reaches further back: a later date never
skips what a pass would read. Threads
are cached after the shared Slack redaction pass and the channel's memory is
rebuilt at most every 6 hours when something changed.

## Who gets a channel recalled

Only the channel's current members. Each sync pass lists the channel's members
and matches them to Auto Ontology users by email (`users.lookupByEmail`):

- Only users whose email is verified count: users who sign in through SSO, and
  users marked verified (the bootstrap admin, accepted invites). An account
  whose email an admin typed in is never matched.
- The person who chose the channel gets it recalled only if they are a member
  too.
- Someone who leaves the channel stops getting it recalled once a sync next
  lists its members, usually within about half an hour of the last pass; there
  is no fixed deadline. Which Slack user an email belongs to is looked up again
  once a day, or at once when the user's email changes.

## Things to know

- Admins do not see Slack memory in File Management; it is managed in the Slack
  settings under Configurations.
- **Edits and deletes** are seen only within the trailing 7-day window. A
  deleted message and an edited first message are picked up; an edited reply
  only by a backfill.
- **Sessions are UTC days** — a conversation is split by UTC calendar day.
- **Unreadable channels.** If the bot is removed from a channel the status shows
  _Invite the bot_, and nobody gets the channel recalled until a sync can list
  its members again; the same goes for a revoked token or a missing scope.
  Past 7 days unreadable the channel is disabled, and what it taught is kept
  until the channel is removed. That is judged on a read that fails, so a bot
  invited back in the meantime keeps syncing. Enabling it again starts the 7
  days over.
- **Turning a channel off** stops its sync and keeps what it taught, but nobody
  gets it recalled until it is turned on again and a sync lists its members.
- **One workspace.** The settings connect one workspace; disconnect it to
  connect another.
- **Free-plan workspaces** only expose the last 90 days of history.
- **Removing** a channel or disconnecting a workspace deletes the memory it wrote
  (turns, graph, vectors) and, for a workspace, the stored token. Both stay
  available in the settings while Learn from Slack Channels is off.
- Messages from bots and workflows are attributed to "Unknown User".

## Upgrading: Conversation Memory is now the master switch

This release puts every conversation memory source under **Conversation
Memory** (`conversation_enabled`). Check two settings after upgrading:

- **Verify Conversation Memory is gone.** The `conversation_verify_enabled`
  flag, its toggle and the `CONVERSATION_VERIFY_ENABLED` variable are no longer
  read: graph builds check their edges against the turns whenever Conversation
  Memory is on. With memory on and verification previously off, builds now make
  the extra model calls, and may drop edges the turns do not support.
- **Learn from App Chats needs Conversation Memory.** An instance with only
  `app_conversation_enabled` on stops remembering app chats until Conversation
  Memory is turned on too.

## API

`/api/slack/connections`, `/api/slack/connections/{id}/{test,channels}`,
`/api/slack/channels[/{id}]`, `POST /api/slack/sync`; see `docs/openapi/backend.json`.
