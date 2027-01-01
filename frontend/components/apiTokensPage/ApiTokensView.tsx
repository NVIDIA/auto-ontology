// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Dropdown, TextInput } from '@/common/Input';
import { useCallback, useEffect, useState } from 'react';
import { apiTokensApi, type ApiToken } from '@/api/apiTokens';
import type { ResponseWithError } from '@/api/types';
import { Button, CopyButton } from '@/common/Button';
import { formatDate } from '@/common/date';
import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';
import { ConfirmModal } from '@/common/modal';
import { ModalCreateNewItem } from '@/common/modal/ModalCreateNewItem';
import { PopoverMenu } from '@/common/PopoverMenu';
import { Table } from '@/common/Table';
import { Text } from '@/common/Text';
import { SettingsSection } from '@/components/settings/SettingsSection';
import { TextVariant } from '@/enums/text';
import { Toast } from '@/common/Toast';
import { ButtonTheme, Size } from '@/enums/button';
import { ToastVariant } from '@/enums/toast';
import type { TableColumn } from '@/types/table';

// `undefined` days = never expires, which is what an unattended script wants.
const EXPIRY_OPTIONS: { label: string; days?: number }[] = [
	{ label: 'Never' },
	{ label: '30 Days', days: 30 },
	{ label: '90 Days', days: 90 },
	{ label: '1 Year', days: 365 },
];

const isExpired = (token: ApiToken): boolean =>
	token.expires_at != null && new Date(token.expires_at).getTime() <= Date.now();

/**
 * Self-service API tokens for scripting. The plaintext token exists only in the
 * creation response, so it is surfaced once in a dismissible panel and never
 * refetched — the list can only ever show the leading characters.
 */
export const ApiTokensView = () => {
	const [tokens, setTokens] = useState<ApiToken[]>([]);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<string | null>(null);

	const [creating, setCreating] = useState(false);
	const [createOpen, setCreateOpen] = useState(false);
	const [name, setName] = useState('');
	const [expiryIndex, setExpiryIndex] = useState(0);
	const [createError, setCreateError] = useState<string | null>(null);
	const [freshToken, setFreshToken] = useState<string | null>(null);

	const [revoking, setRevoking] = useState<ApiToken | null>(null);
	const [revokeBusy, setRevokeBusy] = useState(false);
	const [revokeError, setRevokeError] = useState<string | null>(null);

	const applyList = useCallback((res: ResponseWithError<ApiToken[]>) => {
		if (res.error) {
			setError(res.message ?? 'Failed to load API tokens.');
			return;
		}
		setError(null);
		setTokens(res);
	}, []);

	const refresh = useCallback(async () => applyList(await apiTokensApi.list()), [applyList]);

	useEffect(() => {
		let cancelled = false;
		void apiTokensApi.list().then((res) => {
			if (cancelled) return;
			applyList(res);
			setLoading(false);
		});
		return () => {
			cancelled = true;
		};
	}, [applyList]);

	const openCreate = () => {
		setName('');
		setExpiryIndex(0);
		setCreateError(null);
		setCreateOpen(true);
	};

	const handleCreate = async () => {
		const trimmed = name.trim();
		if (!trimmed) {
			setCreateError('Give the token a name so you can recognise it later.');
			return;
		}

		setCreating(true);
		setCreateError(null);
		const res = await apiTokensApi.create(trimmed, EXPIRY_OPTIONS[expiryIndex].days);
		setCreating(false);

		if (res.error) {
			setCreateError(res.message ?? 'Failed to create the token.');
			return;
		}

		setCreateOpen(false);
		setFreshToken(res.token);
		await refresh();
	};

	const handleRevoke = async () => {
		if (!revoking) return;
		setRevokeBusy(true);
		setRevokeError(null);
		const res = await apiTokensApi.revoke(revoking.id);
		setRevokeBusy(false);

		if (res.error) {
			setRevokeError(res.message ?? 'Failed to revoke the token.');
			return;
		}

		setRevoking(null);
		await refresh();
	};

	const columns: TableColumn<ApiToken>[] = [
		{
			key: 'name',
			header: 'Name',
			truncate: true,
			cell: (token) => (
				<span className="font-semibold text-heading">{token.name ?? 'Unnamed'}</span>
			),
		},
		{
			key: 'start',
			header: 'Token',
			width: 'w-44',
			nowrap: true,
			// The key is only shown once, when it is created; the list keeps just its first characters.
			cell: (token) =>
				token.start ? (
					<Hint text={`${token.start}… The full key is shown only when it is created.`}>
						<code className="text-xs text-secondary">{token.start}…</code>
					</Hint>
				) : (
					<code className="text-xs text-secondary">—</code>
				),
		},
		{
			key: 'created_at',
			header: 'Created',
			width: 'w-32',
			nowrap: true,
			cell: (token) => formatDate(token.created_at),
		},
		{
			key: 'last_request',
			header: 'Last Used',
			width: 'w-32',
			nowrap: true,
			cell: (token) => (token.last_request ? formatDate(token.last_request) : 'Never'),
		},
		{
			key: 'expires_at',
			header: 'Expires',
			width: 'w-32',
			nowrap: true,
			cell: (token) => {
				if (!token.expires_at) return 'Never';
				return (
					<span className={isExpired(token) ? 'text-error-text' : undefined}>
						{formatDate(token.expires_at)}
					</span>
				);
			},
		},
		{
			key: 'actions',
			header: <span className="sr-only">Actions</span>,
			width: 'w-px',
			nowrap: true,
			// Hugs its button: tighter side padding than the other columns.
			headerClassName: 'px-2!',
			className: 'px-2!',
			cell: (token) => (
				// The AO "System / Menu more" menu, as on the Tags page.
				<span role="presentation" className="flex justify-end">
					<PopoverMenu
						items={[
							{
								label: 'Revoke Token',
								icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
								onClick: () => {
									setRevokeError(null);
									setRevoking(token);
								},
								danger: true,
							},
						]}
						trigger={({ toggle }) => (
							<Button
								theme={ButtonTheme.Icon}
								size={Size.SMALL}
								iconOnly
								type="button"
								onClick={toggle}
								aria-label={`Actions for ${token.name ?? 'token'}`}
							>
								<Icon name={IconName.DotsVertical} className="h-6 w-6" />
							</Button>
						)}
					/>
				</span>
			),
		},
	];

	return (
		<main className="flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system p-10">
			<div className="mx-auto w-full max-w-[900px] space-y-5">
				<div className="flex items-center gap-3">
					<Icon name={IconName.Key} className="h-6 w-6 shrink-0 text-body" />
					<Text as="h1" variant={TextVariant.PageTitle}>
						API Tokens
					</Text>
				</div>

				<SettingsSection
					title="API Tokens"
					hint="Call the Auto Ontology API from scripts without signing in. A token acts as you: it can do exactly what your account can, and nothing more."
					bodyClassName="flex flex-col gap-5"
					action={
						<Button
							theme={ButtonTheme.Primary}
							size={Size.REGULAR}
							iconPosition="left"
							type="button"
							onClick={openCreate}
						>
							<Icon name={IconName.Key} className="h-6 w-6" />
							New Token
						</Button>
					}
				>
					{freshToken ? (
						<div className="rounded-lg border border-action/40 bg-action-light-hover p-4">
							<div className="flex items-start justify-between gap-3">
								<div className="min-w-0">
									<h2 className="text-sm font-semibold text-heading">
										Copy your token now
									</h2>
									<p className="mt-1 text-xs text-body dark:text-secondary">
										Auto Ontology stores only a hash of it, so this is the one
										and only time it can be shown. Send it as the{' '}
										<code>x-api-key</code> header.
									</p>
								</div>
								<Button
									theme={ButtonTheme.Outline}
									size={Size.REGULAR}
									onClick={() => setFreshToken(null)}
								>
									Done
								</Button>
							</div>
							<div className="group mt-3 flex items-center gap-2 rounded-md bg-surface-code px-3 py-2">
								<code className="min-w-0 flex-1 truncate text-xs text-light">
									{freshToken}
								</code>
								<CopyButton text={freshToken} className="opacity-100" />
							</div>
						</div>
					) : null}

					{loading ? <p className="text-sm text-secondary">Loading…</p> : null}

					{!loading ? (
						<Table
							columns={columns}
							rows={tokens}
							rowKey={(token) => token.id}
							emptyMessage="No API Tokens Yet"
							emptyIcon={IconName.Key}
						/>
					) : null}
				</SettingsSection>
			</div>

			<ModalCreateNewItem
				open={createOpen}
				onClose={() => setCreateOpen(false)}
				error={createError}
				icon={IconName.Key}
				title="New API Token"
				submitLabel={creating ? 'Creating…' : 'Create Token'}
				canSubmit={!creating}
				submitting={creating}
				onSubmit={handleCreate}
			>
				<label className="block space-y-1">
					<span className="block text-sm font-semibold text-body">Name</span>
					<TextInput
						value={name}
						maxLength={64}
						placeholder="nightly-report script"
						onChange={(event) => setName(event.target.value)}
					/>
				</label>

				<label className="block space-y-1">
					<span className="block text-sm font-semibold text-body">Expires</span>
					<Dropdown
						value={expiryIndex}
						options={EXPIRY_OPTIONS.map((option, index) => ({
							value: index,
							label: option.label,
						}))}
						onChange={setExpiryIndex}
					/>
				</label>
			</ModalCreateNewItem>

			<ConfirmModal
				open={revoking !== null}
				title="Revoke Token"
				message={
					<>
						Any script using <strong>{revoking?.name ?? 'this token'}</strong> will stop
						working immediately. This cannot be undone.
					</>
				}
				confirmLabel="Revoke"
				confirming={revokeBusy}
				error={revokeError}
				onConfirm={handleRevoke}
				onCancel={() => setRevoking(null)}
			/>

			<Toast
				open={error !== null}
				message={error ?? ''}
				variant={ToastVariant.Error}
				onClose={() => setError(null)}
			/>
		</main>
	);
};
