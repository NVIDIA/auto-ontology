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
	const error = loadError?.message ?? null;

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

		// Optimistic update — applied before the write so the checkbox doesn't
		// snap back while it is out.
		await patchConnections((prev) =>
			prev.map((c) =>
				c.database_name === databaseName
					? { ...c, connection: { ...c.connection, sso_federation: enabled } }
					: c,
			),
		);

		const res = await connectionsApi.setSsoFederation(databaseName, enabled);
		setSsoFederationPending(null);

		if (res.error) {
			// Revert optimistic update on failure.
			await patchConnections((prev) =>
				prev.map((c) =>
					c.database_name === databaseName
						? { ...c, connection: { ...c.connection, sso_federation: !enabled } }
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
			<div className="mb-5 flex items-center gap-3">
				<Icon name={IconName.Connection} className="h-6 w-6 shrink-0 text-body" />
				<h1 className="text-xl font-semibold text-heading">Connections</h1>
			</div>
			{envSection && <div className="mb-10">{envSection}</div>}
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
				<div className="flex h-full w-full flex-1 flex-col items-center justify-center gap-3 px-6">
					<p className="text-sm text-error-text">{error}</p>
					<Button
						theme={ButtonTheme.Secondary}
						size={Size.REGULAR}
						type="button"
						onClick={() => {
							void refetch();
						}}
					>
						Retry
					</Button>
				</div>
			</>
		);
	}

	return (
		<>
			{header}
			<div className="flex h-full w-full min-w-0 flex-1 flex-col items-start">
				{connections.length === 0 ? (
					<EmptyState
						variant={EmptyStateVariant.Borderless}
						illustration={<Placeholders.NoConnections />}
						title="No Connections Created Yet"
						action={{
							shadow: false,
							label: 'Create New Connection',
							icon: IconName.Database,
							onClick: handleCreateConnection,
						}}
					/>
				) : (
					<div className="flex w-full flex-col items-start gap-5">
						<div className="flex w-full justify-end">
							<Button
								theme={ButtonTheme.Primary}
								size={Size.REGULAR}
								type="button"
								onClick={handleCreateConnection}
								iconPosition="left"
							>
								<Icon name={IconName.Database} className="h-6 w-6" />
								Create New Connection
							</Button>
						</div>
						<ConnectionsInfoCardView
							connections={connections}
							onEdit={handleEditConnection}
							onDelete={handleDeleteRequest}
							onSsoFederationChange={(databaseName, enabled) => {
								void handleSsoFederationChange(databaseName, enabled);
							}}
							ssoFederationPending={ssoFederationPending}
						/>
					</div>
				)}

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
