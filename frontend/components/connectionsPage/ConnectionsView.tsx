// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { UploadCleanupChoice } from './UploadedDatabaseFiles';
import { describeCleanup, isUploadedPath, uploadVersion } from '@/lib/database-uploads';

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

type RemovalStage = 'confirm' | 'status' | 'cleanup' | 'review-file';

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
	const [deletingConnection, setDeletingConnection] = useState<Connection | null>(null);
	const [removeUpload, setRemoveUpload] = useState(false);
	const [removalStage, setRemovalStage] = useState<RemovalStage>('confirm');
	const [cleanupMessage, setCleanupMessage] = useState('');
	const [deleting, setDeleting] = useState(false);
	const [deleteError, setDeleteError] = useState<string | null>(null);
	const [ssoFederationPending, setSsoFederationPending] = useState<string | null>(null);
	const [ssoError, setSsoError] = useState<string | null>(null);

	const handleCreateConnection = () => {
		setCleanupMessage('');
		setEditingConnection(null);
		setConnectionModalOpen(true);
	};

	const handleEditConnection = (connection: Connection) => {
		setCleanupMessage('');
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
		setCleanupMessage('');
		setDeleteError(null);
		setRemoveUpload(false);
		setRemovalStage('confirm');
		setDeletingConnection(
			connections.find((row) => row.database_name === databaseName) ?? null,
		);
	};

	const handleDeleteClose = () => {
		if (deleting) return;
		setDeletingConnection(null);
		setDeleteError(null);
	};

	const settings = deletingConnection?.connection;
	const uploadPath =
		settings && 'file_path' in settings && isUploadedPath(settings.file_path)
			? settings.file_path
			: null;

	const name = deletingConnection?.database_name ?? '';
	const prompt = {
		confirm: {
			title: 'Remove Connection',
			message: `Remove ${name}? The connection is removed immediately and its ingested data is cleaned up in the background. This action cannot be undone.`,
			confirm: removeUpload ? 'Remove connection and file' : 'Remove',
			cancel: 'Cancel',
		},
		status: {
			title: 'Check removal status',
			message: `Check whether the name ${name} is still in use.`,
			confirm: 'Check removal status',
			cancel: 'Close',
		},
		cleanup: {
			title: 'Connection removed',
			message: 'The connection has been removed.',
			confirm: removeUpload ? 'Retry cleanup' : 'Close',
			cancel: 'Close',
		},
		'review-file': {
			title: 'Review retained file',
			message: `No active connection uses the name ${name}. The status check could not confirm who removed the connection. Review the retained file (version ${uploadPath && uploadVersion(uploadPath)}) before deleting it.`,
			confirm: 'Delete retained file',
			cancel: 'Keep file',
		},
	}[removalStage];

	const handleDeleteConfirm = async () => {
		if (!deletingConnection || deleting) return;
		setDeleting(true);
		setDeleteError(null);
		try {
			if (removalStage === 'confirm' || removalStage === 'status') {
				const checkRemoval = removalStage === 'status';
				const version = deletingConnection.removal_version;
				if (!version) {
					setDeletingConnection(null);
					void invalidateConnectionList(queryClient);
					setCleanupMessage(
						'A connection version is required. Refresh the list and confirm the current connection.',
					);
					return;
				}
				const res = checkRemoval
					? await connectionsApi.removalStatus(name)
					: await connectionsApi.delete(name, version);
				if (checkRemoval) void invalidateConnectionList(queryClient);
				if (res.error) {
					if (!checkRemoval && res.status === 412) {
						setDeletingConnection(null);
						void invalidateConnectionList(queryClient);
						setCleanupMessage(
							res.message ?? 'The connection changed. Review it before removing it.',
						);
						return;
					}
					setRemovalStage('status');
					setDeleteError(res.message ?? 'Failed to delete connection.');
					return;
				}
				const vaultNotice = res.data.credential_cleanup_pending
					? ' Vault credential cleanup is pending. Keep Vault deletion access enabled until cleanup finishes.'
					: '';
				if (checkRemoval) {
					setCleanupMessage(`No active connection uses the name ${name}.${vaultNotice}`);
					if (removeUpload && uploadPath) {
						setRemoveUpload(false);
						setRemovalStage('review-file');
					} else {
						setDeletingConnection(null);
					}
					return;
				}
				if (vaultNotice) setCleanupMessage(`Removed ${name}.${vaultNotice}`);
				setRemovalStage('cleanup');
				await patchConnections((prev) => prev.filter((c) => c.database_name !== name));
			}
			if (removeUpload && uploadPath) {
				const res = await connectionsApi.cleanupUploads([uploadPath]);
				if (res.error) {
					setDeleteError(
						res.message ?? 'Could not clean up uploaded files. Please retry.',
					);
					return;
				}
				const message = describeCleanup(res);
				if (res.failed.length) {
					setDeleteError(message);
					return;
				}
				setCleanupMessage((previous) => [previous, message].filter(Boolean).join(' '));
			}
			setDeletingConnection(null);
		} finally {
			setDeleting(false);
		}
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

	// Settings displays deployment-managed connections read-only.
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
					dismissible
					open={deletingConnection !== null}
					title={prompt.title}
					message={
						deletingConnection ? (
							<>
								{prompt.message}
								{uploadPath && removalStage !== 'status' && (
									<UploadCleanupChoice
										paths={[uploadPath]}
										remove={removeUpload}
										onChange={setRemoveUpload}
										disabled={deleting}
									/>
								)}
							</>
						) : null
					}
					cancelLabel={prompt.cancel}
					confirmLabel={prompt.confirm}
					confirmDisabled={removalStage === 'review-file' && !removeUpload}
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
					onCleanup={setCleanupMessage}
				/>

				<Toast
					open={Boolean(cleanupMessage)}
					message={cleanupMessage}
					variant={ToastVariant.Info}
					onClose={() => setCleanupMessage('')}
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
