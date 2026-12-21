// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { requests } from './requests';
import type {
	SlackAvailableChannel,
	SlackChannelSync,
	SlackConnection,
	SlackConnectionCreated,
} from '@/types/slack';
import type { ApiResponse } from './types';

const id = encodeURIComponent;

export const slackApi = {
	connections: (): Promise<ApiResponse<SlackConnection[]>> => requests.get('slack/connections'),

	/** Checks with Slack that the token is the workspace's, then keeps it in Vault. */
	connect: (workspace: string, token: string) =>
		requests.post<{ data: SlackConnectionCreated }>('slack/connections', { workspace, token }),

	test: (connectionId: string) =>
		requests.post<{ data: { team_name: string } }>(
			`slack/connections/${id(connectionId)}/test`,
		),

	/** Forgets what the workspace's channels taught, and its token. */
	disconnect: (connectionId: string) =>
		requests.delete<{ data: { deleted: boolean } }>(`slack/connections/${id(connectionId)}`),

	/** The channels the bot is in. A channel missing here needs /invite in Slack. */
	available: (connectionId: string): Promise<ApiResponse<SlackAvailableChannel[]>> =>
		requests.get(`slack/connections/${id(connectionId)}/channels`),

	channels: (): Promise<ApiResponse<SlackChannelSync[]>> => requests.get('slack/channels'),

	choose: (connectionId: string, channelId: string, databaseName: string) =>
		requests.post<{ data: SlackChannelSync }>('slack/channels', {
			connection_id: connectionId,
			channel_id: channelId,
			database_name: databaseName,
		}),

	setEnabled: (channelSyncId: string, enabled: boolean) =>
		requests.patch<{ data: SlackChannelSync }>(`slack/channels/${id(channelSyncId)}`, {
			enabled,
		}),

	/** Stops learning from the channel and forgets what it taught. */
	remove: (channelSyncId: string) =>
		requests.delete<{ data: { deleted: boolean } }>(`slack/channels/${id(channelSyncId)}`),

	/** Syncs now instead of at the next pass. */
	syncNow: (channelSyncId?: string) =>
		requests.post<{ data: { started: boolean } }>(
			channelSyncId ? `slack/sync?channel=${id(channelSyncId)}` : 'slack/sync',
		),
};
