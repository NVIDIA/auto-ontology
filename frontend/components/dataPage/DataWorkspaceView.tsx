// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useRouter, useSearchParams } from 'next/navigation';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { SidePanelLayout } from '@/common/SidePanelLayout';
import { DataWorkspaceSkeleton } from './CatalogListParts';
import type { NodePatch } from '@/api/types';
import type { BreadcrumbItem } from '@/common/Breadcrumbs';
import { EmptyState } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { useBreadcrumbTrail } from '@/contexts/BreadcrumbContext';
import { DataModels } from '@/enums/datasources';
import { EmptyStateVariant } from '@/enums/emptyState';
import { TagItemType } from '@/enums/tags';
import { ToastVariant } from '@/enums/toast';
import { DataTree } from './DataTree';
import { DataConnectorCards } from './DataConnectorCards';
import { DatabaseSchemas } from './DatabaseSchemas';
import { SchemaTables } from './SchemaTables';
import { SinglePageView, type SinglePageFormat } from '@/common/SinglePageView';
import type { ComposerEditValue } from '@/common/SinglePageComposer';
import { Toast } from '@/common/Toast';
import type {
	ConnectorEdit,
	SchemaEdit,
	SchemaSaveResult,
	TableEdit,
} from '@/types/dataConnectors';
import type { Column, Database, Schema, Table } from '@/types/datasources';
import { isCatalogBranchLoadedForFocus } from '@/lib/data/catalog-branch-loaded';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { buildTreeFocusPageFormat, resolveTreeNode } from '@/lib/data/tree-focus-page';
import { TAGS_SECTION_ID, fetchTagOptions, stagedTagIds, syncTags } from '@/lib/tags';
import { canEditEntity } from '@/lib/owners';
import { fetchOwnerDirectory, ownerQueries } from '@/lib/queries/owners';
import { useSession } from '@/auth/auth-client';
import {
	mergeColumnsIntoTable,
	mergeSchemasIntoDatabase,
	mergeTablesIntoSchema,
	patchNodeInTree,
} from '@/lib/data/datasource-tree-merge';
import { saveSchemaTags } from '@/lib/data/schema-tags';
import { datasources } from '@/api/datasources';
import { useCelebrateOnSave } from '@/hooks/useCelebrateOnSave';
import type { TagChip } from '@/types/tags';
import type { SupplementNote } from '@/types/terms';
import { supplementsApi } from '@/api/settings';
import { removeSupplementNote } from '@/lib/supplement-sections';

export type DataWorkspaceViewProps = Record<string, never>;

type CatalogNodePatch = Partial<Database> & Partial<Schema> & Partial<Table> & Partial<Column>;

const catalogTrail = (focusId: string | null, databases: Database[]): BreadcrumbItem[] => {
	const resolved = resolveTreeNode(focusId, databases);
	// Each level wears its own icon from the design library.
	const CRUMB_ICONS = ['database', 'schema', 'table', 'column'] as const;
	const crumb = (label: string, ...ids: string[]): BreadcrumbItem => ({
		label,
		href: catalogPathFromFocusId(ids.join('|')),
		icon: CRUMB_ICONS[ids.length - 1],
	});

	switch (resolved.type) {
		case DataModels.DB: {
			const { database } = resolved;
			return [crumb(database.name, database.id)];
		}
		case DataModels.SCHEMA: {
			const { database, schema } = resolved;
			return [
				crumb(database.name, database.id),
				crumb(schema.schema_name, database.id, schema.id),
			];
		}
		case DataModels.TABLE: {
			const { database, schema, table } = resolved;
			return [
				crumb(database.name, database.id),
				crumb(schema.schema_name, database.id, schema.id),
				crumb(table.name, database.id, schema.id, table.id),
			];
		}
		case DataModels.COLUMN: {
			const { database, schema, table, column } = resolved;
			return [
				crumb(database.name, database.id),
				crumb(schema.schema_name, database.id, schema.id),
				crumb(table.name, database.id, schema.id, table.id),
				crumb(column.column_name, database.id, schema.id, table.id, column.id),
			];
		}
		default:
			return [];
	}
};

/**
 * Which kind of tag target the focused node is, or null for the kinds that
 * carry no tags.
 *
 * Read off the focus path — `dbId|schemaId|tableId|columnId` truncated to the
 * depth opened — rather than off the tree, so it also answers before the branch
 * has been hydrated, which is when the page decides whether to read the tags.
 */
const focusedTagType = (focusId: string | null): TagItemType | null => {
	const depth = focusId?.split('|').filter((segment) => segment.length > 0).length ?? 0;
	if (depth === 2) return TagItemType.Schema;
	if (depth === 3) return TagItemType.Table;
	if (depth === 4) return TagItemType.Column;
	return null;
};

/** The id of the catalog node the focus path ends at. */
const focusedNodeId = (focusId: string | null): string | undefined =>
	focusId
		?.split('|')
		.filter((segment) => segment.length > 0)
		.at(-1);

/**
 * The Supplements' notes on the focused table or column; none for the other
 * kinds, or when they cannot be read, which leaves the rest of the page as it is.
 */
const fetchFocusedSupplementNotes = async (focusId: string | null): Promise<SupplementNote[]> => {
	const tagType = focusedTagType(focusId);
	const nodeId = focusedNodeId(focusId);
	if (nodeId == null) return [];
	try {
		if (tagType === TagItemType.Table) {
			return (await supplementsApi.getNotes({ tableId: nodeId })).data;
		}
		if (tagType === TagItemType.Column) {
			return (await supplementsApi.getNotes({ columnId: nodeId })).data;
		}
	} catch {
		return [];
	}
	return [];
};

export function DataWorkspaceView() {
	// Where the tag picker's options are read from — shared with every other
	// page that offers them, so walking the tree doesn't re-read the
	// vocabulary at each table and column.
	const queryClient = useQueryClient();
	const { data: session } = useSession();
	const { data: owners = [] } = useQuery(ownerQueries.all());
	const router = useRouter();
	const searchParams = useSearchParams();
	const rawFocus = searchParams.get('focus');
	const treeFocusId = rawFocus != null && rawFocus.trim() !== '' ? rawFocus.trim() : null;

	// Certifying saves immediately, but the confetti waits for Save. Moving to
	// another node ends the edit session, so it drops any pending celebration.
	const {
		begin: beginCelebration,
		reset: resetCelebration,
		celebrate: celebrateSave,
	} = useCelebrateOnSave();
	useEffect(() => {
		resetCelebration();
	}, [treeFocusId, resetCelebration]);

	const [databases, setDatabases] = useState<Database[]>([]);
	const [loadError, setLoadError] = useState<string | null>(null);
	const [certError, setCertError] = useState<string | null>(null);
	const [loading, setLoading] = useState(true);

	const databasesRef = useRef<Database[]>([]);
	const [treeDatabases, setTreeDatabases] = useState<Database[]>([]);
	const [treeDataEpoch, setTreeDataEpoch] = useState(0);
	const treeEpochFlushRef = useRef<ReturnType<typeof setTimeout> | null>(null);
	const inFlightRef = useRef(false);

	const workspaceDb = databases[0];
	const workspaceDataId = workspaceDb?.id ?? '';

	const fetchDatabases = useCallback(async () => {
		if (inFlightRef.current) return;
		inFlightRef.current = true;
		setLoading(true);
		try {
			const res = await datasources.getDBs();
			if (res.error) {
				setLoadError(res.message ?? 'Failed to load databases');
				return;
			}
			const next = res.data ?? [];
			setLoadError(null);
			const prevIds = new Set(databasesRef.current.map((d) => d.id));
			const nextIds = new Set(next.map((d) => d.id));
			const sameWorkspace =
				prevIds.size === nextIds.size && [...nextIds].every((id) => prevIds.has(id));
			databasesRef.current = next;
			setDatabases(next);
			if (!sameWorkspace) {
				setTreeDatabases(next);
				setTreeDataEpoch((n) => n + 1);
			}
		} finally {
			inFlightRef.current = false;
			setLoading(false);
		}
	}, []);

	useEffect(() => {
		void fetchDatabases();
	}, [fetchDatabases]);

	// Auto-retry whenever the tab regains focus while we're in an error state
	// (typical case: backend was briefly down on a different terminal).
	useEffect(() => {
		if (loadError == null) return undefined;
		const onFocus = () => {
			void fetchDatabases();
		};
		window.addEventListener('focus', onFocus);
		return () => window.removeEventListener('focus', onFocus);
	}, [loadError, fetchDatabases]);

	useEffect(
		() => () => {
			if (treeEpochFlushRef.current != null) {
				clearTimeout(treeEpochFlushRef.current);
				treeEpochFlushRef.current = null;
			}
		},
		[],
	);

	const handleTreeDataUpdated = useCallback((dbs: Database[]) => {
		databasesRef.current = dbs;
		if (treeEpochFlushRef.current != null) return;
		treeEpochFlushRef.current = setTimeout(() => {
			treeEpochFlushRef.current = null;
			setTreeDatabases(databasesRef.current);
			setTreeDataEpoch((n) => n + 1);
		}, 0);
	}, []);

	const hydrateBranchForFocus = useCallback(async (focusId: string | null) => {
		if (!focusId) return;
		const parts = focusId.split('|').filter((p) => p.length > 0);
		const dbId = parts[0];
		if (!dbId) return;

		const dbs = databasesRef.current;
		if (!dbs.some((d) => d.id === dbId)) return;
		if (isCatalogBranchLoadedForFocus(dbs, focusId)) return;

		const schemaId = parts[1];
		const tableId = parts[2];

		let next = databasesRef.current;
		const db = next.find((d) => d.id === dbId);
		if (db && db.schemas.length === 0) {
			const r = await datasources.getSchemasForDatabase(dbId);
			if (r.error || !r.data) return;
			next = mergeSchemasIntoDatabase(next, dbId, r.data);
		}

		if (schemaId !== undefined && schemaId !== '') {
			const sch = next.find((d) => d.id === dbId)?.schemas.find((s) => s.id === schemaId);
			if (sch && sch.tables.length === 0 && (sch.tables_count ?? 0) > 0) {
				const r = await datasources.getTablesForSchema(schemaId);
				if (r.error || !r.data) return;
				next = mergeTablesIntoSchema(next, schemaId, r.data);
			}
		}

		if (parts.length >= 3 && tableId !== undefined && tableId !== '') {
			const sch2 = next.find((d) => d.id === dbId)?.schemas.find((s) => s.id === schemaId);
			const tbl = sch2?.tables.find((t) => t.id === tableId);
			if (tbl && tbl.columns.length === 0 && tbl.columns_count > 0) {
				const r = await datasources.getColumnsForTable(tableId);
				if (r.error || !r.data) return;
				next = mergeColumnsIntoTable(next, tableId, r.data);
			}
		}

		databasesRef.current = next;
	}, []);

	const getSinglePage = useCallback(
		async (_dataId: string, treeFocus: string | null): Promise<SinglePageFormat> => {
			// The picker's options are read only for the kinds that have a tags
			// section, and beside the hydration rather than after it.
			const [, tagOptions, ownerDirectory, supplementNotes] = await Promise.all([
				hydrateBranchForFocus(treeFocus),
				focusedTagType(treeFocus) == null ? [] : fetchTagOptions(queryClient),
				fetchOwnerDirectory(queryClient),
				fetchFocusedSupplementNotes(treeFocus),
			]);
			return buildTreeFocusPageFormat(
				treeFocus,
				databasesRef.current,
				tagOptions,
				ownerDirectory,
				supplementNotes,
				removeSupplementNote(focusedNodeId(treeFocus) ?? '', () =>
					setTreeDataEpoch((n) => n + 1),
				),
			);
		},
		[hydrateBranchForFocus, queryClient],
	);

	const focusedEntityId = useMemo(() => {
		if (!treeFocusId) return null;
		const segments = treeFocusId.split('|').filter((s) => s.length > 0);
		return segments[segments.length - 1] ?? null;
	}, [treeFocusId]);

	const handleDataTableRowClick = useCallback(
		(sectionId: string, rowId: string) => {
			const parentDepthBySection: Record<string, number> = {
				'all-databases': 0,
				'child-schemas': 1,
				'child-tables': 2,
				'child-columns': 3,
			};
			const parentDepth = parentDepthBySection[sectionId];
			if (parentDepth == null) return;

			const parentSegments =
				parentDepth === 0
					? []
					: (treeFocusId?.split('|').filter((segment) => segment.length > 0) ?? []).slice(
							0,
							parentDepth,
						);
			if (parentSegments.length !== parentDepth) return;

			router.push(catalogPathFromFocusId([...parentSegments, rowId].join('|')));
		},
		[router, treeFocusId],
	);

	// A table's page goes back to its schema's tables, a column's to its table.
	const detailBack = (() => {
		const resolved = resolveTreeNode(treeFocusId, treeDatabases);
		if (resolved.type === DataModels.TABLE) {
			const { database, schema } = resolved;
			return {
				href: catalogPathFromFocusId(`${database.id}|${schema.id}`),
				label: schema.schema_name,
			};
		}
		if (resolved.type === DataModels.COLUMN) {
			const { database, schema, table } = resolved;
			return {
				href: catalogPathFromFocusId(`${database.id}|${schema.id}|${table.id}`),
				label: table.name,
			};
		}
		return undefined;
	})();

	// Breadcrumbs live in the top bar, so the workspace names the catalog node
	// it has open rather than drawing a second trail of its own.
	useBreadcrumbTrail(catalogTrail(treeFocusId, treeDatabases));

	// Merges a patch into the matching catalog node anywhere in the tree and
	// bumps the epoch so the detail page rebuilds with the new values.
	const applyNodePatch = useCallback((entityId: string, patch: CatalogNodePatch) => {
		if (!entityId || Object.keys(patch).length === 0) return;
		const [updated, found] = patchNodeInTree(databasesRef.current, entityId, patch);
		if (!found) return;
		databasesRef.current = updated;
		setTreeDatabases(updated);
		setTreeDataEpoch((n) => n + 1);
	}, []);

	/**
	 * Saves the Edit toolbar's pending edits.
	 *
	 * Written out rather than left to the composer's default `updateNode` path
	 * because tags do not go through that endpoint: they are their own writes,
	 * against a different one, and the rest of the edits are keyed by section
	 * id, which for the editable catalog sections is already `description` /
	 * `sample_values`.
	 *
	 * Nothing is re-read afterwards — the catalog page renders the tree this
	 * component holds, so each write is followed by patching the node it
	 * changed, which is what redraws the page.
	 */
	const handleSave = useCallback(
		async (edits: Record<string, ComposerEditValue>) => {
			if (focusedEntityId == null) {
				return { error: true, message: 'No catalog node is selected' };
			}
			const { [TAGS_SECTION_ID]: tagEdit, ...nodeEdits } = edits;

			// Tags go first: an owner change can take away the very permission the
			// tag writes are checked against.
			const nextTagIds = stagedTagIds(tagEdit);
			const tagType = focusedTagType(treeFocusId);
			if (nextTagIds != null && tagType != null) {
				const focused = resolveTreeNode(treeFocusId, databasesRef.current);
				const current =
					focused.type === DataModels.SCHEMA
						? focused.schema.tags
						: focused.type === DataModels.TABLE
							? focused.table.tags
							: focused.type === DataModels.COLUMN
								? focused.column.tags
								: [];
				const { error, tags } = await syncTags({
					type: tagType,
					itemId: focusedEntityId,
					current: current ?? [],
					nextIds: nextTagIds,
				});
				// Whatever landed is what the node carries now, so the tree is
				// brought up to it either way.
				applyNodePatch(focusedEntityId, { tags });
				if (error != null) {
					return { error: true, message: error };
				}
			}

			if (Object.keys(nodeEdits).length > 0) {
				const nodePatch = { ...nodeEdits } as NodePatch;
				if (nodePatch.owner_id === '') nodePatch.owner_id = null;
				const res = await datasources.updateNode(focusedEntityId, nodePatch);
				if (res.error) {
					return { error: true, message: res.message ?? 'Failed to save changes' };
				}
				applyNodePatch(focusedEntityId, nodePatch as CatalogNodePatch);
			}

			return { error: false };
		},
		[applyNodePatch, focusedEntityId, treeFocusId],
	);

	// Saves one schema from the database page's edit mode, then patches the tree
	// so the node reads the same everywhere.
	const handleSaveSchema = useCallback(
		async (
			databaseId: string,
			schemaId: string,
			patch: SchemaEdit,
		): Promise<SchemaSaveResult> => {
			const { tags: nextTags, ...nodeEdit } = patch;
			let tags: TagChip[] | undefined;
			// Tags first, as in `handleSave`: the owner change may revoke the tag permission.
			if (nextTags != null) {
				const synced = await saveSchemaTags(databaseId, schemaId, nextTags);
				tags = synced.tags;
				if (tags != null) applyNodePatch(schemaId, { tags });
				if (synced.error != null) return { error: true, message: synced.error, tags };
			}
			const nodePatch = { ...nodeEdit } as NodePatch;
			if (Object.keys(nodePatch).length > 0) {
				const res = await datasources.updateNode(schemaId, nodePatch);
				if (res.error) {
					return { error: true, message: res.message ?? 'Failed to save changes', tags };
				}
				applyNodePatch(schemaId, nodePatch as CatalogNodePatch);
			}
			return { error: false, tags };
		},
		[applyNodePatch],
	);

	const handleSaveDatabase = useCallback(
		async (databaseId: string, patch: ConnectorEdit) => {
			const res = await datasources.updateNode(databaseId, patch);
			if (res.error) return { error: true, message: res.message ?? 'Failed to save changes' };
			applyNodePatch(databaseId, patch);
			return { error: false };
		},
		[applyNodePatch],
	);

	// Saves one table from the schema page's edit mode (owner, description), then patches
	// the tree so the node reads the same everywhere.
	const handleSaveTable = useCallback(
		async (table: Table, edit: TableEdit) => {
			const { tags: nextTags, ...nodeEdit } = edit;
			// Tags first, as in `handleSave`: the owner change may revoke the tag permission.
			let tags: TagChip[] | undefined;
			if (nextTags != null) {
				// Tags are their own writes, against a different endpoint.
				const synced = await syncTags({
					type: TagItemType.Table,
					itemId: table.id,
					current: table.tags ?? [],
					nextIds: nextTags.map((tag) => tag.id),
				});
				tags = synced.tags;
				applyNodePatch(table.id, { tags });
				if (synced.error != null) {
					return { error: true, message: synced.error, tags };
				}
			}
			const patch = { ...nodeEdit } as NodePatch;
			if (Object.keys(patch).length > 0) {
				const res = await datasources.updateNode(table.id, patch);
				if (res.error) {
					return { error: true, message: res.message ?? 'Failed to save changes', tags };
				}
				applyNodePatch(table.id, patch as CatalogNodePatch);
			}
			return { error: false, tags };
		},
		[applyNodePatch],
	);

	// Certification saves immediately, independent of the description Save
	// toolbar. Only the Description card carries certification for catalog
	// nodes, so the composer's field id is unused.
	const handleCertificationChange = useCallback(
		async (_id: string, certified: boolean) => {
			if (focusedEntityId == null) return;
			const record = beginCelebration();
			const res = await datasources.updateNode(focusedEntityId, {
				description_certified: certified,
			});
			if (res.error) {
				setCertError(res.message ?? 'Failed to update certification');
				return;
			}
			setCertError(null);
			record(focusedEntityId, certified);
			applyNodePatch(focusedEntityId, { description_certified: certified });
		},
		[applyNodePatch, beginCelebration, focusedEntityId],
	);

	const handleChildCertificationChange = useCallback(
		async (_sectionId: string, rowId: string, certified: boolean): Promise<boolean> => {
			const record = beginCelebration();
			const res = await datasources.updateNode(rowId, {
				description_certified: certified,
			});
			if (res.error) {
				setCertError(res.message ?? 'Failed to update certification');
				return false;
			}
			setCertError(null);
			record(rowId, certified);
			applyNodePatch(rowId, { description_certified: certified });
			return true;
		},
		[applyNodePatch, beginCelebration],
	);

	const catalogActor = session?.user
		? { id: session.user.id, role: session.user.role ?? null }
		: null;
	const focusedCatalogOwnerId = useMemo(() => {
		const resolved = resolveTreeNode(treeFocusId, treeDatabases);
		if (resolved.type === DataModels.DB) return resolved.database.owner_id;
		if (resolved.type === DataModels.SCHEMA) return resolved.schema.owner_id;
		if (resolved.type === DataModels.TABLE) return resolved.table.owner_id;
		return undefined;
	}, [treeFocusId, treeDatabases]);
	const focusedDatabase = useMemo(() => {
		const resolved = resolveTreeNode(treeFocusId, treeDatabases);
		return resolved.type === DataModels.DB ? resolved.database : null;
	}, [treeFocusId, treeDatabases]);
	const canEditFocusedCatalog = canEditEntity({
		user: catalogActor,
		permission: { catalog: ['edit'] },
		ownerId: focusedCatalogOwnerId,
		owners,
	});

	const focusedSchema = useMemo(() => {
		const resolved = resolveTreeNode(treeFocusId, treeDatabases);
		return resolved.type === DataModels.SCHEMA
			? { database: resolved.database, schema: resolved.schema }
			: null;
	}, [treeFocusId, treeDatabases]);

	// Each schema is checked against its own owner, as focusing it would.
	const canEditSchema = (schema: Schema): boolean =>
		canEditEntity({
			user: catalogActor,
			permission: { catalog: ['edit'] },
			ownerId: schema.owner_id,
			owners,
		});

	// Each table is checked against its own owner, as focusing it would.
	const canEditTable = (table: Table): boolean =>
		canEditEntity({
			user: catalogActor,
			permission: { catalog: ['edit'] },
			ownerId: table.owner_id,
			owners,
		});

	if (loadError) {
		return (
			<div className="mx-auto flex w-full max-w-lg flex-1 flex-col items-center justify-center px-4 py-16 text-center">
				<div className="rounded-2xl border border-error-bg bg-surface-default/90 px-8 py-10 shadow-xl shadow-error-bg dark:border-error-bg dark:shadow-none">
					<div
						className="mx-auto mb-4 flex h-14 w-14 items-center justify-center"
						aria-hidden
					>
						<Icon name={IconName.StatusError} className="h-10 w-10" />
					</div>
					<h2 className="text-xl font-semibold text-error-text">
						Couldn&apos;t load databases
					</h2>
					<pre className="mt-4 max-w-full overflow-x-auto rounded-lg border border-error-bg bg-error-bg p-3 text-left text-xs text-error-text dark:border-error-bg dark:bg-error-bg">
						{loadError}
					</pre>
				</div>
			</div>
		);
	}

	if (loading && databases.length === 0) {
		return <DataWorkspaceSkeleton />;
	}

	if (!workspaceDb) {
		return (
			<EmptyState
				variant={EmptyStateVariant.Borderless}
				icon={IconName.Database}
				title="No Databases Found"
			/>
		);
	}

	return (
		<SidePanelLayout
			panelAriaLabel="Datasource tree"
			expandAriaLabel="Expand explorer"
			collapseAriaLabel="Collapse explorer"
			expandedWidthClass="w-[248px]"
			resizable
			panel={
				<DataTree
					key="data-catalog-tree"
					initialDatabases={treeDatabases}
					selectedId={treeFocusId ?? undefined}
					pathBase="/data"
					onTreeDataUpdated={handleTreeDataUpdated}
				/>
			}
		>
			<main className="flex min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system">
				{treeFocusId == null ? (
					<DataConnectorCards
						databases={treeDatabases}
						owners={owners}
						onSaveDatabase={handleSaveDatabase}
						canEditDatabase={(database) =>
							canEditEntity({
								user: catalogActor,
								permission: { catalog: ['edit'] },
								ownerId: database.owner_id,
								owners,
							})
						}
					/>
				) : focusedDatabase != null ? (
					<DatabaseSchemas
						key={focusedDatabase.id}
						database={focusedDatabase}
						owners={owners}
						onSaveSchema={(schemaId, patch) =>
							handleSaveSchema(focusedDatabase.id, schemaId, patch)
						}
						canEditSchema={canEditSchema}
					/>
				) : focusedSchema != null ? (
					<SchemaTables
						key={focusedSchema.schema.id}
						database={focusedSchema.database}
						schema={focusedSchema.schema}
						owners={owners}
						onSaveTable={handleSaveTable}
						canEditTable={canEditTable}
						onSaveSchemaTags={(schema, tags) =>
							handleSaveSchema(focusedSchema.database.id, schema.id, { tags })
						}
						canEditSchemaTags={canEditSchema(focusedSchema.schema)}
					/>
				) : (
					<SinglePageView
						catalogStyle
						back={detailBack}
						dataId={workspaceDataId}
						treeFocusId={treeFocusId}
						treeDataEpoch={treeDataEpoch}
						getSinglePage={getSinglePage}
						onPatchEdits={handleSave}
						onSave={() => {
							celebrateSave();
						}}
						onCancel={() => {
							resetCelebration();
						}}
						onDataTableRowClick={handleDataTableRowClick}
						onCertificationChange={handleCertificationChange}
						onDataTableCertificationChange={handleChildCertificationChange}
						canCertifyDataTableRow={(_sectionId, _rowId, ownerId) =>
							canEditEntity({
								user: catalogActor,
								permission: { catalog: ['edit'] },
								ownerId,
								owners,
							})
						}
						hideEditToolbar={!canEditFocusedCatalog}
					/>
				)}
			</main>
			<Toast
				open={certError != null}
				message={certError ?? ''}
				variant={ToastVariant.Error}
				onClose={() => setCertError(null)}
			/>
		</SidePanelLayout>
	);
}
