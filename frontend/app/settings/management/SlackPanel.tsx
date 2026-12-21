// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { type ReactNode, useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { slackApi } from '@/api/slack';
import { Button } from '@/common/Button';
import { formatDate } from '@/common/date';
import { InfoHint } from '@/common/InfoHint';
import { TextInput } from '@/common/Input/TextInput';
import { ConfirmModal } from '@/common/modal';
import { Spinner } from '@/common/Spinner';
import { Text } from '@/common/Text';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ButtonTheme, Size } from '@/enums/button';
import { ToastVariant } from '@/enums/toast';
import { invalidateSlack, slackQueries } from '@/lib/queries/slack';
import type { SlackChannelSync, SlackConnection, SlackSyncStatus } from '@/types/slack';

const TOAST_MS = 5000;

const STATUS_LABEL: Record<SlackSyncStatus, string> = {
	idle: 'Waiting for first sync',
	syncing: 'Syncing',
	ok: 'Up to date',
	failed: 'Failed',
	needs_invite: 'Invite the bot',
};

type Notice = { message: string; variant: ToastVariant };
type Removal =
	| { kind: 'connection'; item: SlackConnection }
	| { kind: 'channel'; item: SlackChannelSync };

const statusText = (channel: SlackChannelSync): string =>
	channel.status === 'needs_invite'
		? `${STATUS_LABEL.needs_invite}: /invite the bot to #${channel.channel_name} in Slack`
		: STATUS_LABEL[channel.status];

const SLACK_APPS_URL = 'https://api.slack.com/apps';
const SLACK_SCOPES = 'channels:read, channels:history, groups:read, groups:history, users:read';

const TOKEN_IN_DATABASE =
	'Vault is not configured, so the bot token is kept unencrypted in the database. It moves to Vault once Vault is configured.';

const WORKSPACE_HINT = 'How to find the workspace';
const TOKEN_HINT = 'How to get the bot token';

const WORKSPACE_HELP = (
	<div className="space-y-1">
		<p>
			In Slack, click the workspace name at the top left and use the address shown under it,
			such as <code>your-workspace.slack.com</code>.
		</p>
		<p>
			Or open Slack in a browser and use the team ID after <code>app.slack.com/client/</code>{' '}
			(it starts with <code>T</code>).
		</p>
	</div>
);

const TOKEN_HELP = (
	<ol className="list-decimal space-y-1 pl-4">
		<li>
			Open{' '}
			<a
				href={SLACK_APPS_URL}
				target="_blank"
				rel="noopener noreferrer"
				className="text-action-text hover:text-action-fill-hover underline"
			>
				api.slack.com/apps
			</a>{' '}
			in that workspace and choose <strong>Create New App → From a manifest</strong>, using
			the app manifest in the Slack connector docs (read-only scopes: {SLACK_SCOPES}).
		</li>
		<li>
			Choose <strong>Install to Workspace</strong>, then <strong>Allow</strong> (or request an
			admin&apos;s approval).
		</li>
		<li>
			Under <strong>OAuth &amp; Permissions</strong>, copy the{' '}
			<strong>Bot User OAuth Token</strong>. It starts with <code>xoxb-</code>.
		</li>
		<li>
			In Slack, <code>/invite</code> the bot to every channel to learn from.
		</li>
	</ol>
);

const fieldLabel = (text: string, hint: string, help: ReactNode) => (
	<span className="flex items-center gap-1">
		{text}
		<InfoHint hint={hint} content={help} />
	</span>
);

/** Shown under "Learn from Slack Channels" when it is on: connect a workspace, choose its channels. */
export const SlackPanel = () => {
	const queryClient = useQueryClient();
	const connections = useQuery(slackQueries.connections());
	const channels = useQuery(slackQueries.channels());

	const [workspace, setWorkspace] = useState('');
	const [token, setToken] = useState('');
	const [connecting, setConnecting] = useState(false);
	const [notice, setNotice] = useState<Notice | null>(null);
	const [removal, setRemoval] = useState<Removal | null>(null);
	const [removing, setRemoving] = useState(false);
	const [open, setOpen] = useState<string | null>(null);
	const [database, setDatabase] = useState('');

	useEffect(() => {
		if (notice == null) return;
		const timer = window.setTimeout(() => setNotice(null), TOAST_MS);
		return () => window.clearTimeout(timer);
	}, [notice]);

	const refresh = () => void invalidateSlack(queryClient);
	const fail = (message: string | undefined, fallback: string) =>
		setNotice({ message: message ?? fallback, variant: ToastVariant.Error });
	const ok = (message: string) => setNotice({ message, variant: ToastVariant.Success });

	const connect = async () => {
		setConnecting(true);
		const res = await slackApi.connect(workspace.trim(), token.trim());
		setConnecting(false);
		if (res.error) return fail(res.message, 'The workspace could not be connected.');
		setWorkspace('');
		setToken('');
		refresh();
		const team = res.data?.connection.team_name ?? 'Workspace';
		if (res.data?.connection.token_in_database) {
			setNotice({
				message: `${team} connected. ${TOKEN_IN_DATABASE}`,
				variant: ToastVariant.Info,
			});
		} else {
			ok(`${team} connected`);
		}
	};

	const test = async (connection: SlackConnection) => {
		const res = await slackApi.test(connection.id);
		if (res.error) return fail(res.message, 'Slack rejected the token.');
		ok(`Token works for ${res.data?.team_name ?? connection.team_name}`);
	};

	const choose = async (connectionId: string, channelId: string) => {
		const res = await slackApi.choose(connectionId, channelId, database.trim());
		if (res.error) return fail(res.message, 'The channel could not be chosen.');
		refresh();
		ok('Channel chosen. It syncs at the next pass, or sync it now.');
	};

	const toggle = async (channel: SlackChannelSync, enabled: boolean) => {
		const res = await slackApi.setEnabled(channel.id, enabled);
		if (res.error) fail(res.message, 'The channel could not be updated.');
		refresh();
	};

	const syncNow = async (channel?: SlackChannelSync) => {
		const res = await slackApi.syncNow(channel?.id);
		if (res.error) return fail(res.message, 'The sync could not be started.');
		ok('Sync started');
		window.setTimeout(refresh, 1500);
	};

	const confirmRemoval = async () => {
		if (removal == null) return;
		setRemoving(true);
		const res =
			removal.kind === 'connection'
				? await slackApi.disconnect(removal.item.id)
				: await slackApi.remove(removal.item.id);
		setRemoving(false);
		setRemoval(null);
		refresh();
		if (res.error) return fail(res.message, 'It could not be removed.');
		ok('Removed');
	};

	if (connections.isPending || channels.isPending) return <Spinner />;
	if (connections.isError || channels.isError) {
		return (
			<div className="p-6">
				<Text
					text={(connections.error ?? channels.error)?.message ?? 'Failed to load Slack.'}
				/>
			</div>
		);
	}

	return (
		<div className="border-divider bg-surface-default flex flex-col gap-6 rounded-lg border px-4 py-3">
			<section className="flex max-w-md flex-col gap-3">
				<h3 className="text-heading text-sm font-semibold">Connect a workspace</h3>
				<TextInput
					label={fieldLabel('Workspace', WORKSPACE_HINT, WORKSPACE_HELP)}
					value={workspace}
					placeholder="your-workspace.slack.com"
					autoComplete="off"
					onChange={(e) => setWorkspace(e.target.value)}
				/>
				<TextInput
					label={fieldLabel('Bot token', TOKEN_HINT, TOKEN_HELP)}
					type="password"
					value={token}
					placeholder="xoxb-…"
					autoComplete="off"
					onChange={(e) => setToken(e.target.value)}
				/>
				<div>
					<Button
						theme={ButtonTheme.Primary}
						type="button"
						disabled={connecting || workspace.trim() === '' || token.trim() === ''}
						onClick={() => void connect()}
					>
						{connecting ? 'Connecting…' : 'Connect'}
					</Button>
				</div>
			</section>

			{(connections.data ?? []).map((connection) => {
				const mine = (channels.data ?? []).filter((c) => c.connection_id === connection.id);
				return (
					<section key={connection.id} className="flex flex-col gap-3">
						<div className="flex items-center gap-3">
							<span className="text-heading">{`${connection.team_name} (${connection.name})`}</span>
							<Button
								theme={ButtonTheme.Outline}
								size={Size.SMALL}
								type="button"
								onClick={() => void test(connection)}
							>
								Test
							</Button>
							<Button
								theme={ButtonTheme.Outline}
								size={Size.SMALL}
								type="button"
								onClick={() => void syncNow()}
							>
								Sync now
							</Button>
							<Button
								theme={ButtonTheme.DangerOutline}
								size={Size.SMALL}
								type="button"
								onClick={() => setRemoval({ kind: 'connection', item: connection })}
							>
								Disconnect
							</Button>
						</div>
						{connection.token_in_database && (
							<p
								role="status"
								className="bg-warning-bg text-warning-text max-w-prose rounded-lg p-3 text-sm"
							>
								{TOKEN_IN_DATABASE}
							</p>
						)}

						<ul className="flex flex-col gap-2">
							{mine.map((channel) => (
								<li
									key={channel.id}
									className="border-border flex items-center gap-4 rounded-lg border p-3 text-sm"
								>
									<Toggle
										checked={channel.enabled}
										onChange={(next) => void toggle(channel, next)}
										aria-label={`Sync #${channel.channel_name}`}
									/>
									<div className="flex min-w-0 flex-1 flex-col">
										<span className="text-heading">
											{channel.is_private ? '🔒 ' : '#'}
											{channel.channel_name} → {channel.database_name}
										</span>
										<span className="text-body">
											{statusText(channel)} · {channel.threads} threads
											{channel.last_success_at
												? ` · last synced ${formatDate(channel.last_success_at)}`
												: ''}
										</span>
										{channel.error ? (
											<span className="text-danger">{channel.error}</span>
										) : null}
									</div>
									<Button
										theme={ButtonTheme.Minimal}
										size={Size.SMALL}
										type="button"
										onClick={() => void syncNow(channel)}
									>
										Sync
									</Button>
									<Button
										theme={ButtonTheme.DangerOutline}
										size={Size.SMALL}
										type="button"
										onClick={() =>
											setRemoval({ kind: 'channel', item: channel })
										}
									>
										Remove
									</Button>
								</li>
							))}
						</ul>

						<div>
							<Button
								theme={ButtonTheme.Outline}
								size={Size.SMALL}
								type="button"
								onClick={() =>
									setOpen(open === connection.id ? null : connection.id)
								}
							>
								{open === connection.id ? 'Hide channels' : 'Choose channels'}
							</Button>
						</div>
						{open === connection.id ? (
							<AvailableChannels
								connectionId={connection.id}
								database={database}
								setDatabase={setDatabase}
								onChoose={(channelId) => void choose(connection.id, channelId)}
							/>
						) : null}
					</section>
				);
			})}

			<ConfirmModal
				open={removal != null}
				title={removal?.kind === 'connection' ? 'Disconnect workspace' : 'Remove channel'}
				message={
					removal?.kind === 'connection'
						? `Disconnect "${removal.item.team_name}"? Everything its channels taught, and the stored token, are removed. This cannot be undone.`
						: `Stop learning from #${removal?.item.channel_name ?? ''}? What it taught is removed. This cannot be undone.`
				}
				confirmLabel="Remove"
				tone="danger"
				confirming={removing}
				onConfirm={confirmRemoval}
				onCancel={() => setRemoval(null)}
			/>
			<Toast
				open={notice !== null}
				message={notice?.message ?? ''}
				title=""
				variant={notice?.variant}
				onClose={() => setNotice(null)}
			/>
		</div>
	);
};

type AvailableChannelsProps = {
	connectionId: string;
	database: string;
	setDatabase: (value: string) => void;
	onChoose: (channelId: string) => void;
};

/** The channels the bot is in; one it is not in needs /invite first, and is not listed. */
const AvailableChannels = ({
	connectionId,
	database,
	setDatabase,
	onChoose,
}: AvailableChannelsProps) => {
	const available = useQuery(slackQueries.available(connectionId));
	if (available.isPending) return <Spinner />;
	if (available.isError) return <p className="text-body text-sm">{available.error.message}</p>;
	const list = available.data ?? [];
	return (
		<div className="flex max-w-xl flex-col gap-3">
			<TextInput
				label="Database to learn into"
				value={database}
				placeholder="An existing database, or a new name"
				onChange={(e) => setDatabase(e.target.value)}
			/>
			{list.length === 0 ? (
				<p className="text-body text-sm">
					The bot is in no channel yet. Type /invite in a Slack channel to add it.
				</p>
			) : (
				<ul className="flex flex-col gap-1">
					{list.map((channel) => (
						<li key={channel.channel_id} className="flex items-center gap-3 text-sm">
							<span className="text-heading flex-1">
								{channel.is_private ? '🔒 ' : '#'}
								{channel.channel_name}
							</span>
							{channel.sync ? (
								<span className="text-body">Chosen</span>
							) : (
								<Button
									theme={ButtonTheme.Outline}
									size={Size.SMALL}
									type="button"
									disabled={database.trim() === ''}
									onClick={() => onChoose(channel.channel_id)}
								>
									Choose
								</Button>
							)}
						</li>
					))}
				</ul>
			)}
		</div>
	);
};
