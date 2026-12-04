// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useState } from 'react';
import Image from 'next/image';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import type { Database } from '@/types/datasources';
import { zonesApi } from '@/api/zones';
import { datasources } from '@/api/datasources';
import { ModalWithSteps, ConfirmModal } from '@/common/modal';
import { ColorPicker } from '@/components/settings/ColorPicker';
import type { ColorOption } from '@/components/settings/ColorPicker';
import { Button } from '@/common/Button';
import { Toggle } from '@/common/Toggle';
import { Size, ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { SkeletonRows } from '@/common/Skeleton';
import { ProductSpinner } from '@/common/Spinner';
import { PopoverMenu } from '@/common/PopoverMenu';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { DataTreeSelect } from '@/common/DataTreeSelect';
import { mergeSchemasIntoDatabase, mergeTablesIntoSchema } from '@/lib/data/datasource-tree-merge';
import { invalidateZoneList, patchZoneList, zoneQueries } from '@/lib/queries/zones';
import type { Zone, ZoneCreated, ZoneUpdateInput } from '@/types/zones';
import { useSession } from '@/auth/auth-client';
import { Role } from '@/enums/auth';

const ZONE_COLORS: readonly ColorOption[] = [
	{ value: '#0ea5e9', label: 'Sky', colorClass: 'bg-sky-500' },
	{ value: '#8b5cf6', label: 'Violet', colorClass: 'bg-violet-500' },
	{ value: '#ec4899', label: 'Pink', colorClass: 'bg-pink-500' },
	{ value: '#f97316', label: 'Orange', colorClass: 'bg-orange-500' },
	{ value: '#14b8a6', label: 'Teal', colorClass: 'bg-teal-500' },
	{ value: '#eab308', label: 'Amber', colorClass: 'bg-yellow-500' },
];
const DEFAULT_ZONE_COLOR = '#0ea5e9';

const normalizeDescription = (value: string): string | null => {
	const trimmed = value.trim();
	return trimmed === '' ? null : trimmed;
};

const setsAreEqual = (left: Set<string>, right: Set<string>): boolean => {
	if (left.size !== right.size) return false;
	for (const item of left) {
		if (!right.has(item)) return false;
	}
	return true;
};

const normalizeZoneItemSelection = (selected: Set<string>, databases: Database[]): Set<string> => {
	const normalized = new Set<string>();
	const known = new Set<string>();

	const isSchemaFullySelected = (database: Database, schemaId: string): boolean => {
		const schema = database.schemas.find((item) => item.id === schemaId);
		if (schema == null) return false;
		const tables = schema.tables ?? [];
		if (tables.length === 0) {
			return selected.has(schema.id);
		}
		return tables.every((table) => selected.has(table.id));
	};

	const isDatabaseFullySelected = (database: Database): boolean => {
		const schemas = database.schemas ?? [];
		if (schemas.length === 0) {
			return selected.has(database.id);
		}
		return schemas.every((schema) => isSchemaFullySelected(database, schema.id));
	};

	databases.forEach((database) => {
		known.add(database.id);
		if (isDatabaseFullySelected(database)) {
			normalized.add(database.id);
			database.schemas.forEach((schema) => {
				known.add(schema.id);
				schema.tables.forEach((table) => {
					known.add(table.id);
					table.columns.forEach((column) => known.add(column.id));
				});
			});
			return;
		}

		database.schemas.forEach((schema) => {
			known.add(schema.id);
			if (isSchemaFullySelected(database, schema.id)) {
				normalized.add(schema.id);
				schema.tables.forEach((table) => {
					known.add(table.id);
					table.columns.forEach((column) => known.add(column.id));
				});
				return;
			}

			schema.tables.forEach((table) => {
				known.add(table.id);
				if (selected.has(table.id)) {
					normalized.add(table.id);
				}
				table.columns.forEach((column) => known.add(column.id));
			});
		});
	});

	selected.forEach((itemId) => {
		if (!known.has(itemId)) {
			normalized.add(itemId);
		}
	});

	return normalized;
};

const expandInitialZoneItemSelection = (
	selected: Set<string>,
	databases: Database[],
): Set<string> => {
	const expanded = new Set<string>(selected);
	let changed = true;

	while (changed) {
		changed = false;
		databases.forEach((database) => {
			if (expanded.has(database.id)) {
				database.schemas.forEach((schema) => {
					if (!expanded.has(schema.id)) {
						expanded.add(schema.id);
						changed = true;
					}
				});
			}

			database.schemas.forEach((schema) => {
				if (!expanded.has(schema.id)) return;
				schema.tables.forEach((table) => {
					if (!expanded.has(table.id)) {
						expanded.add(table.id);
						changed = true;
					}
				});
			});
		});
	}

	return expanded;
};

// ---------------------------------------------------------------------------
// ZoneCard
// ---------------------------------------------------------------------------

const ZoneCard = ({
	zone,
	isAdmin,
	toggling,
	onEdit,
	onDelete,
	onToggleEnabled,
}: {
	zone: Zone;
	isAdmin: boolean;
	toggling: boolean;
	onEdit: (zone: Zone) => void;
	onDelete: (zone: Zone) => void;
	onToggleEnabled: (zone: Zone) => void;
}) => (
	<div
		className={`rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b] p-4 transition-opacity ${zone.enabled ? '' : 'opacity-60'}`}
		style={{ borderTop: `4px solid ${zone.color ?? DEFAULT_ZONE_COLOR}` }}
	>
		<div className="flex items-start justify-between gap-4">
			<div className="min-w-0">
				<div className="flex items-center gap-2">
					<Text as="h2" text={zone.name} variant={TextVariant.Heading} />
					{!zone.enabled ? (
						<span className="shrink-0 rounded-full bg-zinc-200 px-2 py-0.5 text-xs font-semibold text-body uppercase dark:bg-zinc-700">
							Disabled
						</span>
					) : null}
				</div>
				<p className="mt-1 text-xs text-secondary">{zone.label}</p>
			</div>
			<div className="flex shrink-0 items-start gap-2">
				{isAdmin ? (
					<Toggle
						checked={zone.enabled}
						aria-label={zone.enabled ? `Disable ${zone.name}` : `Enable ${zone.name}`}
						disabled={toggling}
						onChange={() => onToggleEnabled(zone)}
					/>
				) : null}
				<div className="relative">
					<PopoverMenu
						items={[
							{
								label: 'Edit',
								icon: <Icon name={IconName.Pencil} className="h-6 w-6" />,
								onClick: () => onEdit(zone),
							},
							{
								label: 'Delete',
								icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
								onClick: () => onDelete(zone),
								danger: true,
							},
						]}
						trigger={({ toggle }) => (
							<Button
								theme={ButtonTheme.IconNeutral}
								size={Size.SMALL}
								iconOnly
								type="button"
								onClick={toggle}
								aria-label="Zone actions"
							>
								<Icon name={IconName.DotsVertical} className="h-6 w-6" />
							</Button>
						)}
					/>
				</div>
			</div>
		</div>
		<p className="mt-3 text-sm text-body">
			{zone.description?.trim() ? zone.description : 'No description'}
		</p>
	</div>
);

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function ZonesSettingsPage() {
	const { data: session } = useSession();
	const currentUserId = session?.user?.id ?? '';
	const isAdmin = session?.user?.role === Role.Admin;
	const queryClient = useQueryClient();

	const [modalMode, setModalMode] = useState<'create' | 'edit'>('create');
	const [editingZoneId, setEditingZoneId] = useState<string | null>(null);

	// Prefetched by the root layout for this same account, so the cards are
	// usually drawn on the first pass rather than after a round trip. Held off
	// until the session names a user: the list is read on their behalf, and
	// `uid` is what the route scopes it by.
	const {
		data: zones = [],
		isPending,
		error: loadError,
	} = useQuery({ ...zoneQueries.list(currentUserId), enabled: currentUserId !== '' });
	const loading = isPending || currentUserId === '';
	const error = loadError?.message ?? null;

	/**
	 * Writes the zones a change has just produced back to where they are read
	 * from, so a create, a rename or a toggle redraws without re-reading the
	 * list. The same entry the layout filled, which is what keeps the page and
	 * the cache from drifting apart.
	 */
	const patchZones = useCallback(
		(update: (held: Zone[]) => Zone[]) => patchZoneList(queryClient, currentUserId, update),
		[queryClient, currentUserId],
	);

	const [modalOpen, setModalOpen] = useState(false);
	const [activeStep, setActiveStep] = useState(0);
	const [name, setName] = useState('');
	const [description, setDescription] = useState('');
	const [color, setColor] = useState<string>(DEFAULT_ZONE_COLOR);
	const [treeDatabases, setTreeDatabases] = useState<Database[]>([]);
	const [treeLoading, setTreeLoading] = useState(false);
	const [treeError, setTreeError] = useState<string | null>(null);
	const [treeExpandSelectedOnlyKey, setTreeExpandSelectedOnlyKey] = useState(0);
	const [selectedItems, setSelectedItems] = useState<Set<string>>(new Set());
	const [editItemsHydrated, setEditItemsHydrated] = useState(false);
	const [initialEditName, setInitialEditName] = useState('');
	const [initialEditDescription, setInitialEditDescription] = useState<string | null>(null);
	const [initialEditColor, setInitialEditColor] = useState<string | null>(null);
	const [initialEditSelectedItems, setInitialEditSelectedItems] = useState<Set<string>>(
		new Set(),
	);
	const [submitting, setSubmitting] = useState(false);
	const [submitError, setSubmitError] = useState<string | null>(null);
	const [confirmDeleteZone, setConfirmDeleteZone] = useState<Zone | null>(null);
	const [deleteError, setDeleteError] = useState<string | null>(null);
	const [deletingZone, setDeletingZone] = useState(false);
	const [togglingZoneId, setTogglingZoneId] = useState<string | null>(null);
	const [toggleError, setToggleError] = useState<string | null>(null);

	const normalizedName = name.trim();
	const normalizedDescription = normalizeDescription(description);
	const nameExists = zones.some((zone) => {
		if (editingZoneId != null && zone.id === editingZoneId) {
			return false;
		}
		return zone.name.trim().toLowerCase() === normalizedName.toLowerCase();
	});
	const normalizedSelectedItems = normalizeZoneItemSelection(selectedItems, treeDatabases);
	const normalizedInitialEditSelectedItems = normalizeZoneItemSelection(
		expandInitialZoneItemSelection(initialEditSelectedItems, treeDatabases),
		treeDatabases,
	);
	const hasNormalizedSelectedData = normalizedSelectedItems.size > 0;
	const hasEditChanges =
		modalMode === 'edit' &&
		(normalizedName !== initialEditName ||
			normalizedDescription !== initialEditDescription ||
			color !== (initialEditColor ?? DEFAULT_ZONE_COLOR) ||
			!setsAreEqual(normalizedSelectedItems, normalizedInitialEditSelectedItems));

	const reloadZones = useCallback(
		() => invalidateZoneList(queryClient, currentUserId),
		[queryClient, currentUserId],
	);

	const openCreateModal = () => {
		setModalMode('create');
		setEditingZoneId(null);
		setName('');
		setDescription('');
		setColor(DEFAULT_ZONE_COLOR);
		setActiveStep(0);
		setTreeDatabases([]);
		setTreeError(null);
		setTreeExpandSelectedOnlyKey((prev) => prev + 1);
		setSelectedItems(new Set());
		setEditItemsHydrated(false);
		setInitialEditName('');
		setInitialEditDescription(null);
		setInitialEditColor(null);
		setInitialEditSelectedItems(new Set());
		setSubmitError(null);
		setModalOpen(true);
	};

	const openEditModal = async (zone: Zone) => {
		setModalMode('edit');
		setEditingZoneId(zone.id);
		setName(zone.name);
		setDescription(zone.description ?? '');
		setColor(zone.color ?? DEFAULT_ZONE_COLOR);
		setActiveStep(0);
		setTreeDatabases([]);
		setTreeError(null);
		setTreeExpandSelectedOnlyKey((prev) => prev + 1);
		setSelectedItems(new Set());
		setEditItemsHydrated(false);
		setInitialEditName(zone.name.trim());
		setInitialEditDescription(normalizeDescription(zone.description ?? ''));
		setInitialEditColor(zone.color ?? DEFAULT_ZONE_COLOR);
		setInitialEditSelectedItems(new Set());
		setSubmitError(null);
		setModalOpen(true);
	};

	const closeZoneModal = () => {
		if (submitting) return;
		setModalOpen(false);
		setSubmitError(null);
	};

	const canSubmit = !submitting && normalizedName.length > 0 && !nameExists;
	const canGoNext = normalizedName.length > 0 && !nameExists;

	// The three tree loaders below list their `useState` setters, which React
	// keeps stable — so the identities here do not change and nothing re-runs
	// because of them. They are named because the compiler's dependency
	// inference reads them as dependencies, and a list it cannot match is one
	// it refuses to preserve.
	const loadTreeDatabases = useCallback(async (): Promise<Database[]> => {
		setTreeLoading(true);
		const response = await datasources.getDBs();
		if (response.error) {
			setTreeError(response.message ?? 'Failed to load catalog data.');
			setTreeDatabases([]);
			setTreeLoading(false);
			return [];
		}
		const nextDatabases = response.data ?? [];
		setTreeError(null);
		setTreeDatabases(nextDatabases);
		setTreeLoading(false);
		return nextDatabases;
	}, [setTreeLoading, setTreeError, setTreeDatabases]);

	const hydrateTreeForSelectedItems = useCallback(
		async (baseDatabases: Database[], selected: Set<string>): Promise<Database[]> => {
			if (selected.size === 0 || baseDatabases.length === 0) return baseDatabases;

			let nextDatabases = baseDatabases;
			const schemaResponses = await Promise.all(
				baseDatabases.map(async (database) => ({
					databaseId: database.id,
					response: await datasources.getSchemasForDatabase(database.id),
				})),
			);
			schemaResponses.forEach(({ databaseId, response }) => {
				if (response.error || !response.data) return;
				nextDatabases = mergeSchemasIntoDatabase(nextDatabases, databaseId, response.data);
			});

			const schemaNodes = nextDatabases.flatMap((database) =>
				database.schemas.map((schema) => ({
					schemaId: schema.id,
					databaseName: database.name,
				})),
			);
			const tableResponses = await Promise.all(
				schemaNodes.map(async (schemaNode) => ({
					schemaId: schemaNode.schemaId,
					response: await datasources.getTablesForSchema(schemaNode.schemaId, {
						databaseName: schemaNode.databaseName,
					}),
				})),
			);
			tableResponses.forEach(({ schemaId, response }) => {
				if (response.error || !response.data) return;
				nextDatabases = mergeTablesIntoSchema(nextDatabases, schemaId, response.data);
			});

			return nextDatabases;
		},
		[],
	);

	const loadSchemasForDatabase = useCallback(
		async (dbId: string) => {
			const response = await datasources.getSchemasForDatabase(dbId);
			if (response.error || !response.data) return [];
			setTreeDatabases((prev) => mergeSchemasIntoDatabase(prev, dbId, response.data ?? []));
			return response.data ?? [];
		},
		[setTreeDatabases],
	);

	const loadTablesForSchema = useCallback(
		async (schemaId: string) => {
			const response = await datasources.getTablesForSchema(schemaId);
			if (response.error || !response.data) return;
			setTreeDatabases((prev) => mergeTablesIntoSchema(prev, schemaId, response.data ?? []));
		},
		[setTreeDatabases],
	);

	const goToDataStep = async () => {
		if (!canGoNext || submitting) return;
		let effectiveSelectedItems = selectedItems;

		if (modalMode === 'edit' && editingZoneId != null && !editItemsHydrated) {
			const detailResponse = await zonesApi.getById(editingZoneId, currentUserId);
			if (detailResponse.error) {
				setSubmitError(detailResponse.message ?? 'Failed to load zone items.');
			} else {
				const itemIds = detailResponse.data?.items.map((item) => item.id) ?? [];
				effectiveSelectedItems = new Set(itemIds);
				setSelectedItems(effectiveSelectedItems);
				setInitialEditSelectedItems(new Set(itemIds));
			}
			setEditItemsHydrated(true);
		}

		setActiveStep(1);
		let nextDatabases = await loadTreeDatabases();

		if (modalMode === 'edit') {
			setTreeLoading(true);
			nextDatabases = await hydrateTreeForSelectedItems(
				nextDatabases,
				effectiveSelectedItems,
			);
			setTreeDatabases(nextDatabases);
			setTreeLoading(false);
		}
		setTreeExpandSelectedOnlyKey((prev) => prev + 1);
	};

	const handleSubmit = async () => {
		if (!canSubmit || activeStep !== 1) return;
		setSubmitting(true);
		setSubmitError(null);

		if (modalMode === 'create') {
			if (!hasNormalizedSelectedData) {
				setSubmitting(false);
				return;
			}
			const response = await zonesApi.create({
				name: normalizedName,
				description: normalizedDescription ?? undefined,
				color,
				items: Array.from(normalizedSelectedItems),
				created_by: currentUserId,
			});

			if (response.error) {
				setSubmitting(false);
				setSubmitError(response.message ?? 'Failed to create zone.');
				return;
			}

			const created: ZoneCreated | undefined = response.data;
			if (created != null) {
				const { id, name: n, label, description: d, color: c, enabled: en } = created;
				await patchZones((prev) => {
					const next = [
						...prev.filter((z) => z.id !== created.id),
						{
							id,
							name: n,
							label,
							description: d,
							color: c,
							enabled: en,
						},
					];
					return next.sort((a, b) => a.name.localeCompare(b.name));
				});
			} else {
				await reloadZones();
			}
			setSubmitting(false);
			setModalOpen(false);
			return;
		}

		if (editingZoneId == null || !hasEditChanges) {
			setSubmitting(false);
			return;
		}

		const patch: ZoneUpdateInput = {};
		if (normalizedName !== initialEditName) {
			patch.name = normalizedName;
		}
		if (normalizedDescription !== initialEditDescription) {
			patch.description = normalizedDescription;
		}
		if (color !== (initialEditColor ?? DEFAULT_ZONE_COLOR)) {
			patch.color = color;
		}
		if (!setsAreEqual(normalizedSelectedItems, normalizedInitialEditSelectedItems)) {
			patch.items = Array.from(normalizedSelectedItems);
		}

		const hasFieldChanges = Object.keys(patch).length > 0;
		const response = hasFieldChanges ? await zonesApi.update(editingZoneId, patch) : null;

		setSubmitting(false);

		if (response && response.error) {
			setSubmitError(response.message ?? 'Failed to update zone.');
			return;
		}

		const updated = response?.data;
		if (updated != null) {
			await patchZones((prev) =>
				prev.map((zone) =>
					zone.id === updated.id
						? {
								...zone,
								name: updated.name,
								description: updated.description,
								color: updated.color,
							}
						: zone,
				),
			);
		} else {
			await reloadZones();
		}
		setModalOpen(false);
	};

	const handleRequestZoneDelete = (zone: Zone) => {
		setDeleteError(null);
		setConfirmDeleteZone(zone);
	};

	const handleCancelZoneDelete = () => {
		if (deletingZone) return;
		setConfirmDeleteZone(null);
		setDeleteError(null);
	};

	const handleConfirmZoneDelete = async () => {
		if (!confirmDeleteZone) return;
		setDeletingZone(true);
		setDeleteError(null);
		const response = await zonesApi.delete(confirmDeleteZone.id);
		setDeletingZone(false);

		if (response.error) {
			setDeleteError(response.message ?? 'Failed to delete zone.');
			return;
		}

		await patchZones((prev) => prev.filter((zone) => zone.id !== confirmDeleteZone.id));
		setConfirmDeleteZone(null);
	};

	const handleToggleZoneEnabled = async (zone: Zone) => {
		if (togglingZoneId != null) return;
		const nextEnabled = !zone.enabled;
		setTogglingZoneId(zone.id);
		setToggleError(null);
		await patchZones((prev) =>
			prev.map((z) => (z.id === zone.id ? { ...z, enabled: nextEnabled } : z)),
		);

		const response = await zonesApi.setEnabled(zone.id, nextEnabled, currentUserId);
		setTogglingZoneId(null);

		if (response.error) {
			await patchZones((prev) =>
				prev.map((z) => (z.id === zone.id ? { ...z, enabled: zone.enabled } : z)),
			);
			setToggleError(response.message ?? 'Failed to update zone status.');
		}
	};

	const isEmpty = !loading && zones.length === 0;

	return (
		<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system">
			{/* The header stays put while the zones scroll beneath it, like the glossary toolbar. */}
			{!loading && !isEmpty && (
				<div className="sticky top-0 z-10 shrink-0 border-b border-[#e9eaea] bg-surface-system px-7 py-5 sm:px-10 dark:border-[#2e2e33]">
					<div className="mx-auto flex w-full max-w-[900px] items-center gap-3">
						<div className="flex items-center gap-3">
							<Icon name={IconName.Zone} className="h-6 w-6 shrink-0 text-body" />
							<h1 className="text-xl font-semibold text-heading">Zones</h1>
						</div>
						<div className="ml-auto">
							<Button
								theme={ButtonTheme.Primary}
								size={Size.REGULAR}
								type="button"
								onClick={openCreateModal}
								iconPosition="left"
							>
								<Icon name={IconName.Zone} className="h-6 w-6" />
								Create New Zone
							</Button>
						</div>
					</div>
				</div>
			)}
			<div className="flex w-full flex-1 flex-col p-10">
				<div className="mx-auto flex w-full max-w-[900px] flex-1 flex-col gap-5">
					{error ? (
						<div className="rounded-lg border border-error-bg bg-error-bg px-4 py-3 text-sm text-error-text dark:border-error-bg dark:bg-error-bg">
							{error}
						</div>
					) : null}

					{toggleError ? (
						<div className="rounded-lg border border-error-bg bg-error-bg px-4 py-3 text-sm text-error-text dark:border-error-bg dark:bg-error-bg">
							{toggleError}
						</div>
					) : null}

					{loading ? (
						// Nothing of the page is shown until the list is known: the header and
						// cards, or the empty state, would flash and then be swapped out.
						<div className="flex flex-1 items-center justify-center">
							<ProductSpinner aria-label="Loading zones" />
						</div>
					) : zones.length > 0 ? (
						<div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
							{zones.map((zone) => (
								<ZoneCard
									key={zone.id}
									zone={zone}
									isAdmin={isAdmin}
									toggling={togglingZoneId === zone.id}
									onEdit={(z) => {
										void openEditModal(z);
									}}
									onDelete={handleRequestZoneDelete}
									onToggleEnabled={(z) => {
										void handleToggleZoneEnabled(z);
									}}
								/>
							))}
						</div>
					) : (
						// Same layout and type as the glossary's NoResults: regular-weight message under the art.
						<div
							role="status"
							className="flex w-full flex-1 flex-col items-center justify-center gap-4 text-center"
						>
							<Image
								src="/empty-state/zones-light.svg"
								alt=""
								width={684}
								height={291}
								unoptimized
								className="block h-auto w-full max-w-[684px] dark:hidden"
							/>
							<Image
								src="/empty-state/zones-dark.svg"
								alt=""
								width={684}
								height={291}
								unoptimized
								className="hidden h-auto w-full max-w-[684px] dark:block"
							/>
							<p className="text-sm text-body">No Zones Created Yet</p>
							<Button
								theme={ButtonTheme.Primary}
								size={Size.REGULAR}
								type="button"
								onClick={openCreateModal}
								iconPosition="left"
							>
								<Icon name={IconName.Zone} className="h-6 w-6" />
								Create New Zone
							</Button>
						</div>
					)}
				</div>
			</div>
			<ModalWithSteps
				open={modalOpen}
				onClose={closeZoneModal}
				title={modalMode === 'edit' ? 'Edit Zone' : 'Create New Zone'}
				steps={['Info', 'Data to Connect']}
				activeStep={activeStep}
				onActiveStepChange={(step) => setActiveStep(step)}
				disabledSteps={activeStep === 0 ? [1] : []}
				alert={submitError ?? treeError}
				className="flex w-[760px] max-w-full flex-col"
				footerActions={
					activeStep === 0
						? [
								{
									label: 'Next',
									onClick: () => {
										void goToDataStep();
									},
									disabled: !canGoNext,
								},
							]
						: modalMode === 'create'
							? [
									{
										label: 'Back',
										onClick: () => setActiveStep(0),
										variant: 'outline' as const,
										disabled: submitting,
									},
									{
										label: 'Create Zone',
										onClick: () => {
											void handleSubmit();
										},
										disabled: !hasNormalizedSelectedData,
										loading: submitting,
									},
								]
							: [
									{
										label: 'Back',
										onClick: () => setActiveStep(0),
										variant: 'outline' as const,
										disabled: submitting,
									},
									{
										label: 'Save Changes',
										onClick: () => {
											void handleSubmit();
										},
										disabled: !canSubmit || !hasEditChanges,
										loading: submitting,
									},
								]
				}
			>
				{activeStep === 0 ? (
					<>
						<div className="flex items-end gap-3">
							<div className="flex-1">
								<label className="mb-1.5 block text-sm font-semibold text-heading">
									Name <span className="text-error-text">*</span>
								</label>
								<input
									type="text"
									value={name}
									onChange={(e) => setName(e.target.value)}
									placeholder="Zone Name"
									className={`w-full rounded-lg border bg-surface-default px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary dark:bg-zinc-900 ${nameExists ? 'border-error focus:border-error focus:ring-2 focus:ring-error/30 dark:border-error dark:focus:border-error dark:focus:ring-error/30' : 'border-zinc-200 focus:border-action focus:ring-2 focus:ring-action/30 dark:border-zinc-700'}`}
								/>
								{nameExists ? (
									<p className="mt-1 text-xs text-error-text">
										A zone with this name already exists
									</p>
								) : null}
							</div>
							<ColorPicker
								colors={ZONE_COLORS}
								value={color}
								onChange={setColor}
								fallbackColorClass="bg-sky-500"
							/>
						</div>
						<div>
							<label className="mb-1.5 block text-sm font-semibold text-heading">
								Description
							</label>
							<textarea
								value={description}
								onChange={(e) => setDescription(e.target.value)}
								placeholder="Optional Description"
								rows={3}
								className="w-full resize-y rounded-lg border border-zinc-200 bg-surface-default px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary focus:border-action focus:ring-2 focus:ring-action/30 dark:border-zinc-700 dark:bg-zinc-900"
							/>
						</div>
					</>
				) : (
					<div className="space-y-3">
						<p className="text-sm text-body">Choose data to connect for this zone.</p>
						{treeLoading ? (
							<div
								className="min-h-[220px] py-4"
								role="status"
								aria-label="Loading data tree"
							>
								<SkeletonRows rows={7} />
							</div>
						) : (
							<DataTreeSelect
								databases={treeDatabases}
								selectedItems={selectedItems}
								onSelectedItemsChange={setSelectedItems}
								onLoadSchemas={loadSchemasForDatabase}
								onLoadTables={loadTablesForSchema}
								expandSelectedOnlyKey={treeExpandSelectedOnlyKey}
							/>
						)}
					</div>
				)}
			</ModalWithSteps>
			<ConfirmModal
				open={confirmDeleteZone !== null}
				title="Delete Zone"
				message="Are you sure you want to delete this zone? This action cannot be undone."
				onConfirm={handleConfirmZoneDelete}
				onCancel={handleCancelZoneDelete}
				confirming={deletingZone}
				error={deleteError}
			/>
		</main>
	);
}
