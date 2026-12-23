// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { queryOptions, type QueryClient } from '@tanstack/react-query';

import { slackApi } from '@/api/slack';
import type { SlackAvailableChannel, SlackChannelSync, SlackConnection } from '@/types/slack';

const CONNECTIONS_KEY = ['slack', 'connections'] as const;
const CHANNELS_KEY = ['slack', 'channels'] as const;
const POLL_MS = 5000;
/** How long the list polls after a sync is asked for, before the sync can have marked a channel `syncing`. */
const REQUESTED_SYNC_MS = 60_000;

let syncRequestedAt = 0;

/** Keep polling the channels for a while: a requested sync starts in the background. */
export const expectSync = (): void => {
	syncRequestedAt = Date.now();
};

const unwrap = <T>(res: { error?: boolean; message?: string; data?: T }, fallback: string): T => {
	if (res.error) throw new Error(res.message ?? fallback);
	return res.data as T;
};

export const slackQueries = {
	connections: () =>
		queryOptions({
			queryKey: CONNECTIONS_KEY,
			queryFn: async (): Promise<SlackConnection[]> =>
				unwrap(await slackApi.connections(), 'Failed to load the Slack connections.') ?? [],
		}),
	/** Polls while a channel is syncing, or one was just asked for, so the status settles on screen. */
	channels: () =>
		queryOptions({
			queryKey: CHANNELS_KEY,
			queryFn: async (): Promise<SlackChannelSync[]> =>
				unwrap(await slackApi.channels(), 'Failed to load the Slack channels.') ?? [],
			refetchInterval: (query) =>
				(query.state.data ?? []).some((c) => c.enabled && c.status === 'syncing') ||
				Date.now() - syncRequestedAt < REQUESTED_SYNC_MS
					? POLL_MS
					: false,
		}),
	available: (connectionId: string) =>
		queryOptions({
			queryKey: ['slack', 'available', connectionId] as const,
			queryFn: async (): Promise<SlackAvailableChannel[]> =>
				unwrap(
					await slackApi.available(connectionId),
					'Failed to list the Slack channels.',
				) ?? [],
		}),
};

export const invalidateSlack = (queryClient: QueryClient): Promise<void> =>
	queryClient.invalidateQueries({ queryKey: ['slack'] });
