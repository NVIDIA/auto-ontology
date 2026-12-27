// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { TextInput } from '@/common/Input';
import { SettingsRow } from '@/components/settings/SettingsRow';
import { SettingsSection } from '@/components/settings/SettingsSection';
import { StickyPageHeader } from '@/common/StickyPageHeader';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { useState } from 'react';
import { authApi, type SsoProvider } from '@/api/auth';
import { Button } from '@/common/Button';
import { ConfirmModal } from '@/common/modal';
import { Icon, IconName } from '@/common/icons';
import { Role } from '@/enums/auth';
import { Size, ButtonTheme } from '@/enums/button';
import { ToastVariant } from '@/enums/toast';
import { Toast } from '@/common/Toast';

// Only one provider is supported; its id is a fixed constant. It's the DB key
// and the providerId segment of the native callback (/api/auth/sso/callback/sso).
const SSO_PROVIDER_ID = 'sso';

const NOT_DEFINED = 'Not defined';

type SsoConfigFormProps = {
	initialProviders: SsoProvider[];
	/** Set by the deployment, so shown but not edited here. Null when roles are assigned in the app. */
	groupRoles: {
		claim: string;
		/** Null refuses the sign-in of a user in none of the groups. */
		defaultRole: Role | null;
		roles: { group: string; role: Role }[];
	} | null;
};

const roleLabel: Record<Role, string> = {
	[Role.Admin]: 'Admin',
	[Role.Viewer]: 'Viewer',
};

export const SsoConfigForm = ({ initialProviders, groupRoles }: SsoConfigFormProps) => {
	// Seeded from the server (see page.tsx) so the correct view renders on first
	// paint; re-fetched after register/delete to stay in sync.
	const [providers, setProviders] = useState<SsoProvider[]>(initialProviders);
	const [issuer, setIssuer] = useState('');
	const [clientId, setClientId] = useState('');
	const [clientSecret, setClientSecret] = useState('');
	const [error, setError] = useState<string | null>(null);
	const [message, setMessage] = useState<string | null>(null);
	const [submitting, setSubmitting] = useState(false);
	const [deletingId, setDeletingId] = useState<string | null>(null);
	// The provider whose delete is awaiting confirmation, and why a confirmed delete failed.
	const [confirmingId, setConfirmingId] = useState<string | null>(null);
	const [editMode, setEditMode] = useState(false);

	const handleSubmit = async (event: React.FormEvent) => {
		event.preventDefault();
		setSubmitting(true);
		setError(null);
		setMessage(null);

		// Resolve the provider's endpoints server-side, then register with
		// skipDiscovery (see api/auth.ts).
		const discovered = await authApi.discover(issuer);
		if (discovered.error !== null) {
			setError(discovered.error);
			setSubmitting(false);
			return;
		}

		const result = await authApi.register({
			providerId: SSO_PROVIDER_ID,
			issuer,
			clientId,
			clientSecret,
			discovery: discovered.discovery,
		});

		if (result.error) {
			setError(result.error.message ?? 'Failed to save the SSO provider.');
			setSubmitting(false);
			return;
		}

		setMessage('SSO provider saved.');
		setClientId('');
		setClientSecret('');
		setEditMode(false);
		setSubmitting(false);
		// The public list omits the client ID, so carry the one just saved.
		setProviders(
			(await authApi.listProviders()).map((saved) => ({ ...saved, client_id: clientId })),
		);
	};

	const handleDelete = async (id: string) => {
		setError(null);
		setMessage(null);
		setDeletingId(id);

		// A failed delete closes the confirmation too: providers reuse the same id,
		// so retrying from a stale confirmation could delete a replacement.
		try {
			const result = await authApi.deleteProvider(id);

			if (result.error) {
				setError(result.error.message ?? 'Failed to delete the SSO provider.');
				return;
			}

			setMessage(`SSO provider "${id}" deleted.`);
			setProviders(await authApi.listProviders());
		} catch {
			// A transport failure rejects instead of returning `{ error }`.
			setError('Failed to delete the SSO provider.');
		} finally {
			setConfirmingId(null);
			setDeletingId(null);
		}
	};

	const provider = providers[0];
	// Only adding a provider is offered. Replacing one means deleting it first:
	// a delete-then-register save would leave no provider, and no SSO sign-in,
	// whenever the register step failed.
	const editing = editMode && !provider;
	const dirty = issuer !== '' || clientId !== '' || clientSecret !== '';

	return (
		<div className="h-full overflow-auto p-10">
			<StickyPageHeader contentClassName="max-w-[900px]">
				<div className="flex items-center gap-3">
					<Icon name={IconName.Access} className="h-6 w-6 shrink-0 text-body" />
					<Text as="h1" variant={TextVariant.PageTitle}>
						Single Sign-On (OIDC)
					</Text>
				</div>
			</StickyPageHeader>
			<div className="mx-auto w-full max-w-[900px] space-y-5">
				<SettingsSection
					title="OIDC Provider"
					hint="Configure a single OpenID Connect provider. Endpoints are discovered from the issuer. The client secret is stored securely and never shown again."
					action={
						editing ? (
							<div className="flex items-center gap-2">
								<Button
									theme={ButtonTheme.Outline}
									size={Size.REGULAR}
									type="button"
									disabled={submitting}
									onClick={() => setEditMode(false)}
								>
									Cancel
								</Button>
								<Button
									theme={ButtonTheme.Primary}
									size={Size.REGULAR}
									type="submit"
									form="sso-provider-form"
									disabled={submitting || !dirty}
									iconPosition={submitting ? undefined : 'left'}
								>
									{submitting ? null : (
										<Icon
											name={IconName.Save}
											className="h-6 w-6"
											aria-hidden
										/>
									)}
									{submitting ? 'Saving…' : 'Save Provider'}
								</Button>
							</div>
						) : (
							<div className="flex items-center gap-2">
								{provider ? (
									<Button
										theme={ButtonTheme.DangerSubtle}
										size={Size.REGULAR}
										type="button"
										onClick={() => setConfirmingId(provider.provider_id)}
										disabled={deletingId === provider.provider_id}
									>
										{deletingId === provider.provider_id
											? 'Deleting…'
											: 'Delete Provider'}
									</Button>
								) : (
									<Button
										theme={ButtonTheme.Primary}
										size={Size.REGULAR}
										type="button"
										iconPosition="left"
										onClick={() => {
											setIssuer('');
											setClientId('');
											setClientSecret('');
											setEditMode(true);
										}}
									>
										<Icon name={IconName.Access} className="h-6 w-6" />
										Add Provider
									</Button>
								)}
							</div>
						)
					}
				>
					{!editing ? (
						<div className="flex flex-col gap-3">
							<SettingsRow
								title="Issuer URL"
								icon={IconName.Url}
								description={provider?.issuer ?? NOT_DEFINED}
							/>
							<SettingsRow
								title="Client ID"
								icon={IconName.ClientId}
								description={
									provider ? (provider.client_id ?? '••••••••') : NOT_DEFINED
								}
							/>
							<SettingsRow
								title="Client Secret"
								icon={IconName.Password}
								description={provider ? '••••••••' : NOT_DEFINED}
							/>
						</div>
					) : (
						<form
							id="sso-provider-form"
							onSubmit={handleSubmit}
							className="flex flex-col gap-3"
						>
							<SettingsRow
								title="Issuer URL"
								htmlFor="issuer"
								icon={IconName.Url}
								editable
							>
								<TextInput
									id="issuer"
									type="url"
									required
									placeholder="https://example.okta.com"
									value={issuer}
									onChange={(event) => setIssuer(event.target.value)}
								/>
							</SettingsRow>
							<SettingsRow
								title="Client ID"
								htmlFor="clientId"
								icon={IconName.ClientId}
								editable
							>
								<TextInput
									id="clientId"
									type="text"
									required
									autoComplete="off"
									value={clientId}
									onChange={(event) => setClientId(event.target.value)}
								/>
							</SettingsRow>
							<SettingsRow
								title="Client Secret"
								htmlFor="clientSecret"
								icon={IconName.Password}
								editable
							>
								<TextInput
									id="clientSecret"
									type="password"
									required
									autoComplete="new-password"
									value={clientSecret}
									onChange={(event) => setClientSecret(event.target.value)}
								/>
							</SettingsRow>
						</form>
					)}
				</SettingsSection>
				{groupRoles ? (
					<SettingsSection
						title="Group Roles"
						hint="At every SSO sign-in, a user gets the highest role of their groups. The deployment configuration sets these values."
					>
						<div className="flex flex-col gap-3">
							<SettingsRow
								title="Groups Claim"
								icon={IconName.Access}
								description={groupRoles.claim}
							/>
							{groupRoles.roles.map(({ group, role }) => (
								<SettingsRow
									key={group}
									title={group}
									icon={IconName.User}
									description={roleLabel[role]}
								/>
							))}
							<SettingsRow
								title="Any other group"
								icon={IconName.User}
								description={
									groupRoles.defaultRole
										? roleLabel[groupRoles.defaultRole]
										: 'Cannot sign in'
								}
							/>
						</div>
					</SettingsSection>
				) : null}
			</div>

			<ConfirmModal
				open={confirmingId !== null}
				onCancel={() => {
					if (deletingId === null) setConfirmingId(null);
				}}
				onConfirm={() => (confirmingId === null ? undefined : handleDelete(confirmingId))}
				title="Delete SSO Provider"
				message={
					<>
						Are you sure you want to delete <strong>{confirmingId}</strong>? Users will
						no longer be able to sign in with it. This action cannot be undone.
					</>
				}
				confirming={deletingId !== null}
			/>
			<Toast
				open={error !== null}
				message={error ?? ''}
				variant={ToastVariant.Error}
				onClose={() => setError(null)}
			/>
			<Toast
				open={message !== null}
				message={message ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setMessage(null)}
			/>
		</div>
	);
};
