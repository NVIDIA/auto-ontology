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
import { FIELD_LABEL } from '@/common/Input/fieldStyles';
import { TextInput } from '@/common/Input/TextInput';
import { ConfirmModal } from '@/common/modal';
import { Spinner } from '@/common/Spinner';
import { Text } from '@/common/Text';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ButtonTheme, Size } from '@/enums/button';
import { ToastVariant } from '@/enums/toast';
import { expectSync, invalidateSlack, slackQueries } from '@/lib/queries/slack';
import type {
	SlackAvailableChannel,
	SlackChannelSync,
	SlackConnection,
	SlackSyncStatus,
} from '@/types/slack';

const TOAST_MS = 5000;

const STATUS_LABEL: Record<SlackSyncStatus, string> = {
	idle: 'Waiting for first sync',
	syncing: 'Syncing',
	ok: 'Up to date',
	failed: 'Failed',
	needs_invite: 'Invite the bot',
};

type Notice = { message: string; variant: ToastVariant };

const statusText = (channel: SlackChannelSync): string =>
	channel.status === 'needs_invite'
		? `${STATUS_LABEL.needs_invite}: /invite the bot to #${channel.channel_name} in Slack`
		: STATUS_LABEL[channel.status];

const SLACK_APPS_URL = 'https://api.slack.com/apps';
const SLACK_SCOPES =
	'channels:read, channels:history, groups:read, groups:history, users:read, users:read.email';

const TOKEN_IN_DATABASE =
	'Vault is not configured, so the bot token is kept unencrypted in the database. It moves to Vault once Vault is configured.';

const workspaceOf = (connection: SlackConnection): string => {
	try {
		return new URL(connection.workspace_url).hostname || connection.team_id;
	} catch {
		return connection.team_id;
	}
};

const WORKSPACE_ID = 'slack-workspace';
const TOKEN_ID = 'slack-bot-token';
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
			Open <code>{SLACK_APPS_URL}</code> in that workspace and choose{' '}
			<strong>Create New App → From a manifest</strong>, using the app manifest in the Slack
			connector docs (read-only scopes: {SLACK_SCOPES}).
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

/** A field's label with its hint beside it, outside the label so the label names the input. */
const fieldLabel = (id: string, text: string, hint: string, help: ReactNode) => (
	<div className="flex items-center gap-1">
		<label htmlFor={id} className={FIELD_LABEL}>
			{text}
		</label>
		<InfoHint hint={hint} content={help} />
	</div>
);

const PAUSED_NOTE =
	'Learning from Slack is turned off, so nothing syncs. You can still remove a channel, and what it taught, or disconnect the workspace.';

type SlackPanelProps = {
	/** The feature is off: show only what is stored, so it can still be removed. */
	paused?: boolean;
};

/**
 * Shown under "Learn from Slack Channels": connect a workspace, choose its channels.
 * While the feature is off it stays for a connected workspace, so its channels and
 * token can be removed without turning syncing back on.
 */
export const SlackPanel = ({ paused = false }: SlackPanelProps) => {
	const queryClient = useQueryClient();
	const connections = useQuery(slackQueries.connections());
	const channels = useQuery(slackQueries.channels());

	const [workspace, setWorkspace] = useState('');
	const [token, setToken] = useState('');
	const [connecting, setConnecting] = useState(false);
	const [notice, setNotice] = useState<Notice | null>(null);
	const [removal, setRemoval] = useState<SlackConnection | null>(null);
	const [removing, setRemoving] = useState(false);
	const [forget, setForget] = useState<SlackChannelSync | null>(null);
	const [forgetting, setForgetting] = useState(false);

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

	const choose = async (connectionId: string, channelId: string) => {
		const res = await slackApi.choose(connectionId, channelId);
		if (res.error) return fail(res.message, 'The channel could not be chosen.');
		const sync = await slackApi.syncNow(res.data?.id);
		if (!sync.error) expectSync();
		refresh();
		if (sync.error) return ok('Channel chosen. It syncs at the next pass.');
		ok('Channel chosen. Syncing now.');
	};

	const toggle = async (channel: SlackChannelSync, enabled: boolean) => {
		const res = await slackApi.setEnabled(channel.id, enabled);
		if (res.error) fail(res.message, 'The channel could not be updated.');
		refresh();
	};

	const syncNow = async () => {
		const res = await slackApi.syncNow();
		if (res.error) return fail(res.message, 'The sync could not be started.');
		expectSync();
		refresh();
		ok('Sync started');
	};

	const confirmRemoval = async () => {
		if (removal == null) return;
		setRemoving(true);
		const res = await slackApi.disconnect(removal.id);
		setRemoving(false);
		setRemoval(null);
		refresh();
		if (res.error) return fail(res.message, 'It could not be removed.');
		ok('Disconnected');
	};

	const confirmForget = async () => {
		if (forget == null) return;
		setForgetting(true);
		const res = await slackApi.remove(forget.id);
		setForgetting(false);
		setForget(null);
		refresh();
		if (res.error) return fail(res.message, 'The channel could not be removed.');
		ok('Channel removed');
	};

	const connected = connections.data?.[0];

	if (paused && !connected) return null;
	if (connections.isPending || channels.isPending) return <Spinner aria-label="Loading Slack" />;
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
			{paused ? (
				<p role="status" className="text-body max-w-prose text-sm">
					{PAUSED_NOTE}
				</p>
			) : null}
			{connected ? null : (
				<section className="flex max-w-md flex-col gap-3">
					<h3 className="text-heading text-sm font-semibold">
						Connect a Slack workspace
					</h3>
					<div className="space-y-1">
						{fieldLabel(WORKSPACE_ID, 'Workspace', WORKSPACE_HINT, WORKSPACE_HELP)}
						<TextInput
							id={WORKSPACE_ID}
							value={workspace}
							placeholder="your-workspace.slack.com"
							autoComplete="off"
							onChange={(e) => setWorkspace(e.target.value)}
						/>
					</div>
					<div className="space-y-1">
						{fieldLabel(TOKEN_ID, 'Bot token', TOKEN_HINT, TOKEN_HELP)}
						<TextInput
							id={TOKEN_ID}
							type="password"
							value={token}
							placeholder="xoxb-…"
							autoComplete="off"
							onChange={(e) => setToken(e.target.value)}
						/>
					</div>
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
			)}

			{(connections.data ?? []).map((connection) => {
				const mine = (channels.data ?? []).filter((c) => c.connection_id === connection.id);
				return (
					<section key={connection.id} className="flex flex-col gap-3">
						<div className="flex items-center gap-3">
							<span className="text-heading font-semibold">
								{connection.team_name}
							</span>
							<span className="text-body text-xs">{workspaceOf(connection)}</span>
							<span className="bg-success-bg text-success flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs">
								<span aria-hidden className="bg-success size-1.5 rounded-full" />
								Connected
							</span>
							{paused ? null : (
								<Button
									theme={ButtonTheme.Outline}
									size={Size.SMALL}
									type="button"
									onClick={() => void syncNow()}
								>
									Sync now
								</Button>
							)}
							<Button
								theme={ButtonTheme.DangerOutline}
								size={Size.SMALL}
								type="button"
								onClick={() => setRemoval(connection)}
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

						<Channels
							connectionId={connection.id}
							chosen={mine}
							paused={paused}
							onChoose={(channelId) => void choose(connection.id, channelId)}
							onToggle={(channel, next) => void toggle(channel, next)}
							onRemove={setForget}
						/>
					</section>
				);
			})}

			<ConfirmModal
				open={forget != null}
				title="Remove channel"
				message={`Remove #${forget?.channel_name ?? ''}? Everything it taught is forgotten. This cannot be undone.`}
				confirmLabel="Remove"
				tone="danger"
				confirming={forgetting}
				onConfirm={confirmForget}
				onCancel={() => setForget(null)}
			/>
			<ConfirmModal
				open={removal != null}
				title="Disconnect workspace"
				message={`Disconnect "${removal?.team_name ?? ''}"? Everything its channels taught, and the stored token, are removed. This cannot be undone.`}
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

type ChannelsProps = {
	connectionId: string;
	chosen: SlackChannelSync[];
	paused: boolean;
	onChoose: (channelId: string) => void;
	onToggle: (channel: SlackChannelSync, enabled: boolean) => void;
	onRemove: (channel: SlackChannelSync) => void;
};

/**
 * Every channel the bot is in, plus any chosen one it has since left. Turning a
 * channel on chooses it the first time and re-enables it after that. While the
 * feature is off only the chosen channels are listed, without asking Slack.
 */
const Channels = ({
	connectionId,
	chosen,
	paused,
	onChoose,
	onToggle,
	onRemove,
}: ChannelsProps) => {
	const available = useQuery({ ...slackQueries.available(connectionId), enabled: !paused });
	if (!paused && available.isPending) return <Spinner aria-label="Loading the Slack channels" />;

	const byId = new Map(chosen.map((c) => [c.channel_id, c]));
	const rows: SlackAvailableChannel[] = (paused ? [] : (available.data ?? [])).map((c) => ({
		...c,
		sync: byId.get(c.channel_id) ?? null,
	}));
	const listed = new Set(rows.map((r) => r.channel_id));
	for (const c of chosen) {
		if (!listed.has(c.channel_id)) rows.push({ ...c, sync: c });
	}

	return (
		<div className="flex flex-col gap-3">
			<h4 className="text-heading text-sm font-semibold">Channels to listen to</h4>
			{available.isError ? (
				<p className="text-danger text-sm">{available.error.message}</p>
			) : null}
			{rows.length === 0 ? (
				paused ? (
					<p className="text-body text-sm">No channel is chosen.</p>
				) : available.isSuccess ? (
					<p className="text-body text-sm">
						The bot is in no channel yet. Type /invite in a Slack channel to add it.
					</p>
				) : null
			) : (
				<ul className="flex flex-col gap-2">
					{rows.map(({ channel_id, channel_name, is_private, sync }) => (
						<li
							key={channel_id}
							className="border-border flex items-center gap-4 rounded-lg border p-3 text-sm"
						>
							{paused ? null : (
								<Toggle
									checked={sync?.enabled ?? false}
									onChange={(next) =>
										sync ? onToggle(sync, next) : next && onChoose(channel_id)
									}
									aria-label={`Learn from #${channel_name}`}
								/>
							)}
							<div className="flex min-w-0 flex-1 flex-col">
								<span className="text-heading">
									{is_private ? '🔒 ' : '#'}
									{channel_name}
								</span>
								{sync ? (
									<span className="text-body">
										{statusText(sync)} · {sync.threads} threads
										{sync.last_success_at
											? ` · last synced ${formatDate(sync.last_success_at)}`
											: ''}
									</span>
								) : (
									<span className="text-body">Not learned from</span>
								)}
								{sync?.error ? (
									<span className="text-danger">{sync.error}</span>
								) : null}
							</div>
							{sync ? (
								<Button
									theme={ButtonTheme.DangerOutline}
									size={Size.SMALL}
									type="button"
									onClick={() => onRemove(sync)}
								>
									Remove
								</Button>
							) : null}
						</li>
					))}
				</ul>
			)}
		</div>
	);
};
