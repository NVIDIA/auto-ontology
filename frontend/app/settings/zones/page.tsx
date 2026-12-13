// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { TextInput, Textarea } from '@/common/Input';
import { useCallback, useState } from 'react';
import Image from 'next/image';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import type { Database } from '@/types/datasources';
import { zonesApi } from '@/api/zones';
import { datasources } from '@/api/datasources';
import { ModalWithSteps, ConfirmModal } from '@/common/modal';
import { ColorPicker } from '@/components/settings/ColorPicker';
import { Button } from '@/common/Button';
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
import { Tag } from '@/common/Tag';
import { Toast } from '@/common/Toast';
import { ToastVariant } from '@/enums/toast';
import { FilterMenu, type FilterGroup } from '@/common/FilterMenu';
import { InputsSearch } from '@/common/InputsSearch';
import { SortMenu } from '@/common/SortMenu';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import { MembersSelect } from '@/common/MembersSelect';
import { UserAvatar } from '@/common/UserAvatar';
import { initials } from '@/lib/initials';
import { OwnersSelect } from '@/common/OwnersSelect';
import { findOwner, groupColorClass } from '@/lib/owners';
import { ownerQueries } from '@/lib/queries/owners';
import type { Owner } from '@/types/owners';
import { Hint } from '@/common/Hint';

const SORT_OPTIONS: SortMenuOption<'name'>[] = [{ key: 'name', label: 'Name' }];

const DEFAULT_ZONE_COLOR = '#6bacdb';

const FieldLabel = ({
	icon,
	htmlFor,
	hint,
	info,
	children,
}: {
	icon: IconName;
	htmlFor?: string;
	hint?: string;
	info?: string;
	children: string;
}) => (
	<div className="mb-1.5 flex items-center gap-1.5">
		<Icon name={icon} className="h-6 w-6 shrink-0 text-body" aria-hidden />
		<label htmlFor={htmlFor} className="text-sm font-semibold text-heading">
			{children}
		</label>
		{hint ? <span className="text-sm text-secondary">{hint}</span> : null}
		{info ? (
			<Hint text={info}>
				<span className="flex">
					<Icon
						name={IconName.Info}
						className="h-4 w-4 text-secondary"
						aria-label={info}
					/>
				</span>
			</Hint>
		) : null}
	</div>
);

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

/** Avatars drawn in a zone card's member stack before the rest are left to the count. */
const MEMBER_STACK_LIMIT = 3;

/** A person's photo or initial, or the group glyph on the group's colour. */
const OwnerAvatar = ({ owner }: { owner: Owner }) =>
	owner.kind === 'group' ? (
		<span
			aria-hidden
			className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-light ${groupColorClass(owner.color)}`}
		>
			<Icon name={IconName.Users} className="h-6 w-6" />
		</span>
	) : (
		<UserAvatar size="md" image={owner.image}>
			{initials(owner.name)}
		</UserAvatar>
	);

const ZoneCard = ({
	zone,
	owners,
	isAdmin,
	onEdit,
	onToggleEnabled,
	onDelete,
}: {
	zone: Zone;
	owners: Owner[];
	isAdmin: boolean;
	onEdit: (zone: Zone) => void;
	onToggleEnabled: (zone: Zone) => void;
	onDelete: (zone: Zone) => void;
}) => {
	const zoneColor = zone.color ?? DEFAULT_ZONE_COLOR;
	const owner = findOwner(owners, zone.owner_id);
	const members = (zone.members ?? [])
		.map((memberId) => findOwner(owners, memberId))
		.filter((member): member is Owner => member != null);

	return (
		// "Zone Card": Background/Default, a Grey 200 border, 12px corners and 20px padding.
		<div
			className={`flex flex-col gap-4 rounded-xl border border-[var(--color-menu-divider)] bg-surface-default p-5 transition-opacity ${zone.enabled ? '' : 'opacity-60'}`}
		>
			<div className="flex items-center gap-3.5">
				{/* The zone's colour at 16%, the way the design tints its icon tile. */}
				<span
					aria-hidden
					className="flex size-11 shrink-0 items-center justify-center rounded-xl"
					style={{
						backgroundColor: `color-mix(in srgb, ${zoneColor} 16%, transparent)`,
						color: zoneColor,
					}}
				>
					<Icon name={IconName.Zone} className="h-[22px] w-[22px]" />
				</span>
				<div className="flex min-w-0 flex-1 flex-col">
					<div className="flex min-w-0 items-center gap-2">
						<h2 className="min-w-0 truncate text-base leading-6 font-semibold text-heading">
							{zone.name}
						</h2>
						{!zone.enabled ? <Tag label="Disabled" muted /> : null}
					</div>
					<p className="truncate text-sm leading-5 text-secondary">
						{zone.description?.trim() ? zone.description : 'No description'}
					</p>
				</div>
				<PopoverMenu
					items={[
						{
							label: 'Edit',
							icon: <Icon name={IconName.Pencil} className="h-6 w-6" />,
							onClick: () => onEdit(zone),
						},
						// Suspending a zone without deleting it, and bringing it back: admins only.
						...(isAdmin
							? [
									{
										label: zone.enabled ? 'Disable' : 'Enable',
										icon: (
											<Icon
												name={
													zone.enabled
														? IconName.ToggleOff
														: IconName.ToggleOn
												}
												className="h-6 w-6"
											/>
										),
										onClick: () => onToggleEnabled(zone),
									},
								]
							: []),
						{
							label: 'Delete',
							icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
							onClick: () => onDelete(zone),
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
							aria-label="Zone actions"
						>
							<Icon name={IconName.DotsVertical} className="h-6 w-6" />
						</Button>
					)}
				/>
			</div>
			<div className="h-px w-full bg-[var(--color-menu-divider)]" />
			<div className="flex items-center justify-between gap-4 text-xs leading-[18px]">
				<div className="flex min-w-0 items-center gap-2">
					{members.length > 0 ? (
						<span className="flex shrink-0 items-center">
							{members.slice(0, MEMBER_STACK_LIMIT).map((member, index) => (
								<span
									key={member.id}
									className={`rounded-full ring-2 ring-surface-default ${index > 0 ? '-ml-1' : ''}`}
								>
									<OwnerAvatar owner={member} />
								</span>
							))}
						</span>
					) : null}
					<span
						className={`truncate ${members.length === 0 ? 'text-body' : 'text-secondary'}`}
					>
						{members.length === 0
							? 'No members'
							: `${members.length} ${members.length === 1 ? 'member' : 'members'}`}
					</span>
				</div>
				<div className="flex min-w-0 shrink-0 items-center gap-2">
					<span className="truncate text-body">{owner?.name ?? 'Unassigned'}</span>
					{owner ? (
						<OwnerAvatar owner={owner} />
					) : (
						// The design system's "Unassigned" avatar: the user glyph on the action tint.
						<span
							aria-hidden
							className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-action-selected text-action-text"
						>
							<Icon name={IconName.User} className="h-6 w-6" />
						</span>
					)}
				</div>
			</div>
		</div>
	);
};

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function ZonesSettingsPage() {
	const { data: session } = useSession();
	const isAdmin = session?.user?.role === Role.Admin;
	const currentUserId = session?.user?.id ?? '';
	const queryClient = useQueryClient();

	const [modalMode, setModalMode] = useState<'create' | 'edit'>('create');
	const [togglingZoneId, setTogglingZoneId] = useState<string | null>(null);
	const [toggleError, setToggleError] = useState<string | null>(null);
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
	// Who the owner and member ids name. A failed directory only leaves them unlabelled.
	const { data: owners = [] } = useQuery(ownerQueries.all());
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
	const [query, setQuery] = useState('');
	const [direction, setDirection] = useState<SortDirection>('asc');
	const [ownerFilter, setOwnerFilter] = useState<string[]>([]);
	const [ownerId, setOwnerId] = useState('');
	const [initialOwnerId, setInitialOwnerId] = useState('');
	const [memberIds, setMemberIds] = useState<string[]>([]);
	const [initialMemberIds, setInitialMemberIds] = useState<string[]>([]);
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
	const [toast, setToast] = useState<string | null>(null);
	const [submitting, setSubmitting] = useState(false);
	const [submitError, setSubmitError] = useState<string | null>(null);
	const [confirmDeleteZone, setConfirmDeleteZone] = useState<Zone | null>(null);
	const [deleteError, setDeleteError] = useState<string | null>(null);
	const [deletingZone, setDeletingZone] = useState(false);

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
			ownerId !== initialOwnerId ||
			!setsAreEqual(new Set(memberIds), new Set(initialMemberIds)) ||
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
		setOwnerId(currentUserId);
		setInitialOwnerId(currentUserId);
		setMemberIds([]);
		setInitialMemberIds([]);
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
		setOwnerId(zone.owner_id ?? '');
		setInitialOwnerId(zone.owner_id ?? '');
		setMemberIds(zone.members ?? []);
		setInitialMemberIds(zone.members ?? []);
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
				members: memberIds,
				owner_id: ownerId === '' ? null : ownerId,
				created_by: currentUserId,
			});

			if (response.error) {
				setSubmitting(false);
				setSubmitError(response.message ?? 'Failed to create zone.');
				return;
			}

			const created: ZoneCreated | undefined = response.data;
			if (created != null) {
				const {
					id,
					name: n,
					label,
					description: d,
					color: c,
					enabled: en,
					owner_id,
					members,
				} = created;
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
							owner_id,
							members,
						},
					];
					return next.sort((a, b) => a.name.localeCompare(b.name));
				});
			} else {
				await reloadZones();
			}
			setSubmitting(false);
			setModalOpen(false);
			setToast('New Zone created!');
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
		if (ownerId !== initialOwnerId) {
			patch.owner_id = ownerId === '' ? null : ownerId;
		}
		if (!setsAreEqual(new Set(memberIds), new Set(initialMemberIds))) {
			patch.members = memberIds;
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
								owner_id: updated.owner_id,
								members: updated.members,
							}
						: zone,
				),
			);
		} else {
			await reloadZones();
		}
		setModalOpen(false);
		setToast('Zone updated!');
	};

	// Suspends or restores a zone, shown at once and put back if the request fails.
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

	const isEmpty = !loading && zones.length === 0;

	const needle = query.trim().toLowerCase();
	const visibleZones = zones
		.filter(
			(zone) =>
				(needle === '' ||
					zone.name.toLowerCase().includes(needle) ||
					(zone.description ?? '').toLowerCase().includes(needle)) &&
				(ownerFilter.length === 0 ||
					(zone.owner_id != null && ownerFilter.includes(zone.owner_id))),
		)
		.sort((left, right) => {
			const order = left.name.localeCompare(right.name);
			return direction === 'asc' ? order : -order;
		});
	const filterGroups: FilterGroup[] = [
		{
			key: 'owner',
			label: 'Owner',
			options: owners
				.filter((owner) => zones.some((zone) => zone.owner_id === owner.id))
				.map((owner) => ({ value: owner.id, label: owner.name, owner })),
		},
	];

	return (
		<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system p-10">
			<div className="flex w-full flex-1 flex-col gap-5">
				{!loading && !isEmpty ? (
					<div className="sticky -top-10 z-10 -mx-10 -mt-10 flex flex-col gap-5 border-b border-divider bg-surface-system px-10 pt-10 pb-5">
						<div className="flex items-center gap-3">
							<Icon name={IconName.Zone} className="h-6 w-6 shrink-0 text-body" />
							<Text as="h1" variant={TextVariant.PageTitle}>
								Zones
							</Text>
						</div>
						<div className="flex items-center gap-3">
							<InputsSearch
								value={query}
								onChange={setQuery}
								placeholder="Search Zones…"
								aria-label="Search zones"
								className="min-w-0 flex-1"
							/>
							<FilterMenu
								groups={filterGroups}
								selected={{ owner: ownerFilter }}
								onChange={(_key, values) => setOwnerFilter(values)}
								onReset={() => {
									setOwnerFilter([]);
								}}
							/>
							<SortMenu
								bordered
								options={SORT_OPTIONS}
								sortBy="name"
								direction={direction}
								onChange={(_sortBy, nextDirection) => setDirection(nextDirection)}
							/>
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
				) : null}
				<div className="flex flex-1 flex-col gap-5">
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
						<div className="flex flex-col gap-5">
							{visibleZones.length === 0 ? (
								<p
									role="status"
									className="py-10 text-center text-sm text-secondary"
								>
									No zones match.
								</p>
							) : null}
							{visibleZones.map((zone) => (
								<ZoneCard
									key={zone.id}
									zone={zone}
									owners={owners}
									onEdit={(z) => {
										void openEditModal(z);
									}}
									isAdmin={isAdmin}
									onToggleEnabled={(z) => {
										void handleToggleZoneEnabled(z);
									}}
									onDelete={handleRequestZoneDelete}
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
							<p className="text-sm font-semibold text-body">No Zones Created Yet</p>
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
				titleIcon={IconName.Zone}
				title={modalMode === 'edit' ? 'Edit Zone' : 'Create New Zone'}
				steps={['Information', 'Data To Connect']}
				activeStep={activeStep}
				onActiveStepChange={(step) => setActiveStep(step)}
				disabledSteps={activeStep === 0 ? [1] : []}
				alert={submitError ?? treeError}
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
										label: 'Save',
										icon: IconName.Save,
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
										icon: IconName.Save,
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
					<div className="flex flex-col gap-5">
						<div>
							<FieldLabel
								icon={IconName.Zone}
								htmlFor="zone-name"
								hint="(Max. 25 Characters)"
							>
								Name
							</FieldLabel>
							<div className="flex items-center gap-3">
								<div className="flex-1">
									<TextInput
										id="zone-name"
										type="text"
										maxLength={25}
										value={name}
										onChange={(e) => setName(e.target.value)}
										placeholder="Set Zone Name"
										error={nameExists}
									/>
								</div>
								<ColorPicker value={color} onChange={setColor} />
							</div>
							{nameExists ? (
								<p className="mt-1 text-xs text-error-text">
									A zone with this name already exists
								</p>
							) : null}
						</div>
						<div>
							<FieldLabel icon={IconName.User}>Owner</FieldLabel>
							<OwnersSelect owners={owners} value={ownerId} onChange={setOwnerId} />
						</div>
						<div>
							<FieldLabel
								icon={IconName.Users}
								htmlFor="zone-members"
								hint="(Optional)"
								info="Members are listed on the zone card."
							>
								Zone Members
							</FieldLabel>
							<MembersSelect
								id="zone-members"
								options={owners}
								value={memberIds}
								onChange={setMemberIds}
							/>
						</div>
						<div>
							<FieldLabel
								icon={IconName.Description}
								htmlFor="zone-description"
								hint="(Optional)"
							>
								Description
							</FieldLabel>
							<Textarea
								id="zone-description"
								value={description}
								onChange={(e) => setDescription(e.target.value)}
								placeholder="Add Description"
								rows={3}
							/>
						</div>
					</div>
				) : (
					<div className="space-y-3">
						<FieldLabel icon={IconName.Database} hint="(Optional)">
							Data To Connect
						</FieldLabel>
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
			<Toast
				open={toast !== null}
				message={toast ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setToast(null)}
			/>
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
