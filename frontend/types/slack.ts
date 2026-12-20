// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** A Slack workspace the app reads with a bot token (the token is never returned). */
export type SlackConnection = {
	id: string;
	name: string;
	team_id: string;
	team_name: string;
	bot_user_id: string;
	workspace_url: string;
	created_at: string;
	/** How many channels are chosen for sync. */
	channels: number;
};

export type SlackConnectionCreated = {
	connection: SlackConnection;
	/** False without Vault: the token is then kept nowhere and the sync needs it in the environment. */
	token_stored: boolean;
};

export type SlackSyncStatus = 'idle' | 'syncing' | 'ok' | 'failed' | 'needs_invite';

/** A channel chosen for sync and how its last sync went. */
export type SlackChannelSync = {
	id: string;
	connection_id: string;
	connection_name: string;
	channel_id: string;
	channel_name: string;
	is_private: boolean;
	/** The memory scope the channel is learned into. */
	database_name: string;
	enabled: boolean;
	/** The user who chose it: chat recalls the channel for them alone. */
	created_by: string | null;
	status: SlackSyncStatus;
	error: string | null;
	threads: number;
	last_run_at: string | null;
	last_success_at: string | null;
};

/** A channel the bot is in, with its sync row when chosen. */
export type SlackAvailableChannel = {
	channel_id: string;
	channel_name: string;
	is_private: boolean;
	sync: SlackChannelSync | null;
};
