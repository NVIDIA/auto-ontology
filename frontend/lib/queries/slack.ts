// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { queryOptions, type QueryClient } from '@tanstack/react-query';

import { slackApi } from '@/api/slack';
import type { SlackAvailableChannel, SlackChannelSync, SlackConnection } from '@/types/slack';

const CONNECTIONS_KEY = ['slack', 'connections'] as const;
const CHANNELS_KEY = ['slack', 'channels'] as const;
const POLL_MS = 5000;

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
	/** Polls while a channel is syncing, so the status settles on screen. */
	channels: () =>
		queryOptions({
			queryKey: CHANNELS_KEY,
			queryFn: async (): Promise<SlackChannelSync[]> =>
				unwrap(await slackApi.channels(), 'Failed to load the Slack channels.') ?? [],
			refetchInterval: (query) =>
				(query.state.data ?? []).some((c) => c.enabled && c.status === 'syncing')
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
