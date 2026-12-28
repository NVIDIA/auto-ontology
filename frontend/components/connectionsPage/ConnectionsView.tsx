// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { type ReactNode, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Placeholders } from '@/assets/images/placeholders';
import { Button } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { ToastVariant } from '@/enums/toast';
import { ConnectionsInfoCardView } from '@/components/connectionsPage/ConnectionsInfoCardView';
import { ConnectionModal } from '@/components/connectionsPage/ConnectionModal';
import { ConfirmModal } from '@/common/modal';
import { Toast } from '@/common/Toast';
import { Icon, IconName } from '@/common/icons';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { SettingsSection } from '@/components/settings/SettingsSection';
import { ProductSpinner } from '@/common/Spinner';
import { connectionsApi } from '@/api/connections';
import {
	connectionQueries,
	invalidateConnectionList,
	patchConnectionList,
} from '@/lib/queries/connections';
import type { Connection } from '@/types/connection';

export type ConnectionsViewProps = {
	/** Read-only CONNECTION_STRINGS list, shown above the UI-managed connections. */
	envSection?: ReactNode;
};

export const ConnectionsView = ({ envSection = null }: ConnectionsViewProps) => {
	const queryClient = useQueryClient();

	// Prefetched by the root layout, so the cards are usually drawn on the
	// first pass instead of after the mount's own read.
	const {
		data: connections = [],
		isPending: loading,
		error: loadError,
		refetch,
	} = useQuery(connectionQueries.list());
	const error = loadError ? 'Unable to load connections.' : null;

	/** Where a write puts what it just changed — the list the page reads from. */
	const patchConnections = (update: Parameters<typeof patchConnectionList>[1]) =>
		patchConnectionList(queryClient, update);

	const [connectionModalOpen, setConnectionModalOpen] = useState(false);
	const [editingConnection, setEditingConnection] = useState<Connection | null>(null);
	const [deletingConnection, setDeletingConnection] = useState<string | null>(null);
	const [deleting, setDeleting] = useState(false);
	const [deleteError, setDeleteError] = useState<string | null>(null);
	const [ssoFederationPending, setSsoFederationPending] = useState<string | null>(null);
	const [ssoError, setSsoError] = useState<string | null>(null);

	const handleCreateConnection = () => {
		setEditingConnection(null);
		setConnectionModalOpen(true);
	};

	const handleEditConnection = (connection: Connection) => {
		setEditingConnection(connection);
		setConnectionModalOpen(true);
	};

	const handleConnectionModalClose = () => {
		setConnectionModalOpen(false);
		setEditingConnection(null);
	};

	const handleConnectionModalConfirm = () => {
		handleConnectionModalClose();
		void invalidateConnectionList(queryClient);
	};

	const handleSsoFederationChange = async (databaseName: string, enabled: boolean) => {
		setSsoError(null);
		setSsoFederationPending(databaseName);

		// Captured before the optimistic update so a failed write restores
		// both fields it clears, including a prior invalid-flag warning.
		const previous = connections.find((c) => c.database_name === databaseName)?.connection;
		const previousSsoFederation =
			previous && 'sso_federation' in previous ? previous.sso_federation : undefined;
		const previousSsoFederationInvalid = previous?.sso_federation_invalid;

		// Optimistic update — applied before the write so the checkbox doesn't
		// snap back while it is out.
		await patchConnections((prev) =>
			prev.map((c) =>
				c.database_name === databaseName
					? {
							...c,
							connection: {
								...c.connection,
								sso_federation: enabled,
								sso_federation_invalid: false,
							},
						}
					: c,
			),
		);

		const res = await connectionsApi.setSsoFederation(databaseName, enabled);
		setSsoFederationPending(null);

		if (!res.error && res.data.legacy_copy_cleared === false) {
			// The flag committed; rolling back would show the old value,
			// which is false. Keep it and warn: toggling here would flip
			// the setting back, so cleanup retry is an operator action
			// (re-send the same value), not another click.
			setSsoError(
				'The setting was saved, but the old catalog copy could not be cleared. Please contact an operator to finish cleanup; do not toggle it again.',
			);
			return;
		}

		if (res.error) {
			// Revert optimistic update on failure.
			await patchConnections((prev) =>
				prev.map((c) =>
					c.database_name === databaseName
						? {
								...c,
								connection: {
									...c.connection,
									sso_federation:
										previousSsoFederation !== undefined
											? previousSsoFederation
											: !enabled,
									sso_federation_invalid: previousSsoFederationInvalid,
								},
							}
						: c,
				),
			);
			setSsoError(res.message ?? 'Failed to update connection.');
		}
	};

	const handleDeleteRequest = (databaseName: string) => {
		setDeleteError(null);
		setDeletingConnection(databaseName);
	};

	const handleDeleteClose = () => {
		if (deleting) return;
		setDeletingConnection(null);
		setDeleteError(null);
	};

	const handleDeleteConfirm = async () => {
		if (deletingConnection == null) return;
		setDeleting(true);
		setDeleteError(null);
		const res = await connectionsApi.delete(deletingConnection);
		setDeleting(false);

		if (res.error) {
			setDeleteError(res.message ?? 'Failed to delete connection.');
			return;
		}

		await patchConnections((prev) =>
			prev.filter((c) => c.database_name !== deletingConnection),
		);
		setDeletingConnection(null);
	};

	const header = (
		<>
			<div className="mb-5 flex items-center gap-2">
				<Icon name={IconName.Connection} className="h-6 w-6 shrink-0 text-body" />
				<Text as="h1" variant={TextVariant.PageTitle}>
					Connections
				</Text>
			</div>
			{envSection}
		</>
	);

	// CONNECTION_STRINGS is what the app reads while it is set, so connections
	// made here would not be used: only the connection strings are offered.
	if (envSection) {
		return header;
	}

	// Nothing of the page is shown until the list is known: the title and cards,
	// or the empty state, would flash and then be swapped out.
	if (loading) {
		return (
			<div className="flex flex-1 items-center justify-center">
				<ProductSpinner aria-label="Loading connections" />
			</div>
		);
	}

	if (error) {
		return (
			<>
				{header}
				<SettingsSection title="Connections">
					<div className="flex items-center justify-between gap-4">
						<p className="text-sm text-secondary">
							We couldn’t load your connections. Check your connection and try again.
						</p>
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.REGULAR}
							type="button"
							onClick={() => {
								void refetch();
							}}
						>
							Try again
						</Button>
					</div>
				</SettingsSection>
			</>
		);
	}

	return (
		<>
			{header}
			<div className="flex w-full min-w-0 flex-col">
				<SettingsSection
					title="Your Connections"
					hint="Databases this workspace can read from. Passwords are stored securely and never shown."
					action={
						connections.length > 0 ? (
							<Button
								theme={ButtonTheme.Primary}
								size={Size.REGULAR}
								type="button"
								onClick={handleCreateConnection}
								iconPosition="left"
							>
								<Icon name={IconName.Database} className="h-6 w-6" />
								Add Connection
							</Button>
						) : undefined
					}
				>
					{connections.length === 0 ? (
						<EmptyState
							variant={EmptyStateVariant.Borderless}
							illustration={<Placeholders.NoConnections />}
							title="Connect your first database"
							description="Add a connection to start exploring your data."
							action={{
								shadow: false,
								label: 'Add Connection',
								icon: IconName.Database,
								onClick: handleCreateConnection,
							}}
						/>
					) : (
						<ConnectionsInfoCardView
							connections={connections}
							onEdit={handleEditConnection}
							onDelete={handleDeleteRequest}
							onSsoFederationChange={(databaseName, enabled) => {
								void handleSsoFederationChange(databaseName, enabled);
							}}
							ssoFederationPending={ssoFederationPending}
						/>
					)}
				</SettingsSection>

				<ConfirmModal
					open={deletingConnection !== null}
					title="Remove Connection"
					message={
						deletingConnection ? (
							<>
								Are you sure you want to remove{' '}
								<strong>{deletingConnection}</strong>? The connection goes away
								immediately; its ingested data is cleaned up in the background. This
								action cannot be undone.
							</>
						) : null
					}
					confirmLabel="Remove"
					onConfirm={handleDeleteConfirm}
					onCancel={handleDeleteClose}
					confirming={deleting}
					error={deleteError}
				/>

				<ConnectionModal
					key={`${connectionModalOpen}:${editingConnection?.database_name ?? ''}`}
					open={connectionModalOpen}
					connection={editingConnection}
					onConfirm={handleConnectionModalConfirm}
					onCancel={handleConnectionModalClose}
				/>

				<Toast
					open={ssoError !== null}
					message={ssoError ?? ''}
					variant={ToastVariant.Error}
					onClose={() => setSsoError(null)}
				/>
			</div>
		</>
	);
};
