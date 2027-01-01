// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState } from 'react';
import type { Database, Schema, Table } from '@/types/datasources';
import { DataModels, TableType } from '@/enums/datasources';
import { Checkbox } from '@/common/Checkbox';
import { Icon, IconName } from '@/common/icons';
import { Radio } from '@/common/Radio';
import { Spinner } from '@/common/Spinner';
import { catalogNodeInfo } from '@/components/dataPage/catalog-node-utils';
import { getTableType } from '@/components/dataPage/get-table-type';
import { Text } from '@/common/Text';
import { Hint } from '@/common/Hint';

const treeRowClassName =
	'flex min-h-9 items-center gap-2 rounded-lg px-2 text-sm text-heading hover:bg-action-light-hover';

// The design system's menu item: 32px, square, with the label and its icons
// turning the action green on hover, for a tree that sits inside a dropdown.
const menuRowClassName =
	'group flex min-h-8 cursor-pointer select-none items-center gap-1 pr-2 text-sm leading-5 text-body hover:bg-action-light-hover hover:text-action-text';

export type DataTreeSelectProps = {
	databases: Database[];
	selectedItems: Set<string>;
	onSelectedItemsChange: (next: Set<string>) => void;
	onLoadSchemas: (dbId: string) => Promise<Schema[]>;
	onLoadTables: (schemaId: string) => Promise<void>;
	expandSelectedOnlyKey?: number;
	/**
	 * Whether a schema opens onto its tables.
	 *
	 * Off for a caller that selects places rather than things — the Discovery
	 * data filter picks where a search may look, and a table is what it
	 * returns, so offering tables there would be asking somebody to find what
	 * they are searching for.
	 *
	 * It stops the rows being drawn *and* the tables being loaded, so with it
	 * off `onLoadTables` is never called: a schema with no tables in hand has
	 * no table ids among its descendants, which is what keeps a selection
	 * made here to databases and schemas alone.
	 */
	showTables?: boolean;
	/**
	 * Whether a database opens onto its schemas.
	 *
	 * Off for a caller that selects catalogs rather than places inside them —
	 * Exploration's data filter picks which databases to draw, and a schema
	 * is a level below that.
	 *
	 * It stops the rows being drawn *and* the schemas being loaded, so with
	 * it off `onLoadSchemas` is never called and the selection is database
	 * ids alone. Tables cannot be shown without schemas, so `showTables` is
	 * ignored while this is off.
	 */
	showSchemas?: boolean;
	/**
	 * Whether clicking a row replaces the selection with that row alone.
	 *
	 * Off by default — Discovery and zones tick many nodes at once. On for a
	 * caller that can only draw one database at a time, where a checkbox
	 * that added to the set would let two catalogs through.
	 */
	singleSelect?: boolean;
	/**
	 * Radio group name used when `singleSelect` is on, so the tree's own
	 * radios share a group with an "all" option the caller draws itself.
	 */
	selectionName?: string;
	/**
	 * Whether the tree draws its own bordered box.
	 *
	 * Off inside something that already is one — a popover panel — where a
	 * second border reads as a frame around a frame.
	 */
	framed?: boolean;
	/** Draws the rows as a dropdown menu's items, as the design system has them, instead of as a form's. */
	menu?: boolean;
};

type SelectionState = {
	checked: boolean;
	indeterminate: boolean;
};

export const DataTreeSelect = ({
	databases,
	selectedItems,
	onSelectedItemsChange,
	onLoadSchemas,
	onLoadTables,
	expandSelectedOnlyKey,
	showTables = true,
	showSchemas = true,
	singleSelect = false,
	selectionName,
	framed = true,
	menu = false,
}: DataTreeSelectProps) => {
	const [openIds, setOpenIds] = useState<Record<string, boolean>>({});
	const [loadingIds, setLoadingIds] = useState<Record<string, boolean>>({});
	const [appliedExpandKey, setAppliedExpandKey] = useState<number | undefined>(undefined);
	const showTableRows = showSchemas && showTables;

	const setLoading = (id: string, loading: boolean) => {
		setLoadingIds((prev) => ({ ...prev, [id]: loading }));
	};

	const getSchemaDescendantIds = (schema: Schema): string[] =>
		showTableRows ? schema.tables.map((table) => table.id) : [];

	const getDatabaseDescendantIds = (db: Database): string[] =>
		showSchemas
			? db.schemas.flatMap((schema) => [schema.id, ...getSchemaDescendantIds(schema)])
			: [];

	const getSelectionState = (id: string, descendantIds: string[]): SelectionState => {
		if (descendantIds.length === 0) {
			return { checked: selectedItems.has(id), indeterminate: false };
		}

		const selectedDescendantsCount = descendantIds.reduce(
			(count, nodeId) => count + (selectedItems.has(nodeId) ? 1 : 0),
			0,
		);
		const allDescendantsSelected = selectedDescendantsCount === descendantIds.length;
		const anyDescendantSelected = selectedDescendantsCount > 0;
		const selfSelected = selectedItems.has(id);

		return {
			checked: allDescendantsSelected || (selfSelected && !anyDescendantSelected),
			indeterminate: !allDescendantsSelected && (anyDescendantSelected || selfSelected),
		};
	};

	const toggleSelection = (
		id: string,
		descendantIds: string[],
		selectionState: SelectionState,
	) => {
		if (singleSelect) {
			onSelectedItemsChange(new Set([id, ...descendantIds]));
			return;
		}
		const subtreeIds = [id, ...descendantIds];
		const shouldSelectAll = !selectionState.checked;
		const next = new Set(selectedItems);
		subtreeIds.forEach((nodeId) => {
			if (shouldSelectAll) {
				next.add(nodeId);
			} else {
				next.delete(nodeId);
			}
		});
		onSelectedItemsChange(next);
	};

	const previousChildrenRef = useRef<Record<string, Set<string>>>({});

	useEffect(() => {
		const next = new Set(selectedItems);
		let hasChanges = false;
		const nextPreviousChildren: Record<string, Set<string>> = {};

		databases.forEach((db) => {
			const dbChildren = showSchemas ? db.schemas.map((schema) => schema.id) : [];
			const dbChildrenSet = new Set(dbChildren);
			const previousDbChildren = previousChildrenRef.current[db.id] ?? new Set<string>();
			if (showSchemas && next.has(db.id)) {
				dbChildren.forEach((schemaId) => {
					if (!previousDbChildren.has(schemaId) && !next.has(schemaId)) {
						next.add(schemaId);
						hasChanges = true;
					}
				});
			}
			nextPreviousChildren[db.id] = dbChildrenSet;

			if (!showSchemas) return;

			db.schemas.forEach((schema) => {
				const schemaChildren = showTableRows ? schema.tables.map((table) => table.id) : [];
				const schemaChildrenSet = new Set(schemaChildren);
				const previousSchemaChildren =
					previousChildrenRef.current[schema.id] ?? new Set<string>();
				if (next.has(schema.id)) {
					schemaChildren.forEach((tableId) => {
						if (!previousSchemaChildren.has(tableId) && !next.has(tableId)) {
							next.add(tableId);
							hasChanges = true;
						}
					});
				}
				nextPreviousChildren[schema.id] = schemaChildrenSet;
			});
		});

		previousChildrenRef.current = nextPreviousChildren;

		if (hasChanges) {
			onSelectedItemsChange(next);
		}
	}, [databases, selectedItems, onSelectedItemsChange, showSchemas, showTableRows]);

	// Each new `expandSelectedOnlyKey` opens exactly the nodes that hold a
	// selection, once. That is state following a prop, so it is adjusted while
	// rendering (React re-renders at once, before anything is painted) rather
	// than in an effect that would set it a commit late.
	if (expandSelectedOnlyKey != null && appliedExpandKey !== expandSelectedOnlyKey) {
		setAppliedExpandKey(expandSelectedOnlyKey);

		const nextOpenIds: Record<string, boolean> = {};
		if (showSchemas) {
			databases.forEach((db) => {
				const dbHasSelectedSchema = db.schemas.some(
					(schema) =>
						selectedItems.has(schema.id) ||
						schema.tables.some((table) => selectedItems.has(table.id)),
				);
				if (selectedItems.has(db.id) || dbHasSelectedSchema) {
					nextOpenIds[db.id] = true;
				}

				db.schemas.forEach((schema) => {
					const schemaHasSelectedTable = schema.tables.some((table) =>
						selectedItems.has(table.id),
					);
					if (selectedItems.has(schema.id) || schemaHasSelectedTable) {
						nextOpenIds[schema.id] = true;
					}
				});
			});
		}
		setOpenIds(nextOpenIds);
	}

	const toggleDatabase = async (db: Database) => {
		if (!showSchemas) return;
		const isOpen = openIds[db.id] === true;
		const nextOpen = !isOpen;
		setOpenIds((prev) => ({ ...prev, [db.id]: nextOpen }));
		if (!nextOpen || db.schemas.length > 0) return;
		setLoading(db.id, true);
		try {
			await onLoadSchemas(db.id);
		} finally {
			setLoading(db.id, false);
		}
	};

	const toggleSchema = async (schema: Schema) => {
		if (!showTableRows) return;
		const isOpen = openIds[schema.id] === true;
		const nextOpen = !isOpen;
		setOpenIds((prev) => ({ ...prev, [schema.id]: nextOpen }));
		if (!nextOpen || schema.tables.length > 0 || schema.tables_count === 0) return;
		setLoading(schema.id, true);
		try {
			await onLoadTables(schema.id);
		} finally {
			setLoading(schema.id, false);
		}
	};

	const toggleTable = (table: Table) => {
		setOpenIds((prev) => ({ ...prev, [table.id]: !(prev[table.id] === true) }));
	};

	const loadTablesForSchema = async (
		schema: Schema,
		loadingId: string = schema.id,
	): Promise<void> => {
		if (schema.tables.length > 0 || schema.tables_count === 0) return;
		setLoading(loadingId, true);
		try {
			await onLoadTables(schema.id);
		} finally {
			setLoading(loadingId, false);
		}
	};

	const getCompactDatabaseLabel = (db: Database): string => {
		const shouldCompactSchema = db.num_of_schemas === 1 && db.schemas.length === 1;
		if (!shouldCompactSchema) return db.name;
		const [schema] = db.schemas;
		if (schema.tables_count === 1 && schema.tables.length === 1) {
			return `${db.name}/${schema.schema_name}/${schema.tables[0].name}`;
		}
		return `${db.name}/${schema.schema_name}`;
	};

	const hasCompactDatabaseChildren = (db: Database): boolean => {
		if (db.num_of_schemas !== 1) return true;
		const [schema] = db.schemas;
		if (schema == null) return true;
		return schema.tables_count > 1;
	};

	const toggleCompactDatabase = async (db: Database): Promise<void> => {
		const isOpen = openIds[db.id] === true;
		const nextOpen = !isOpen;
		setOpenIds((prev) => ({ ...prev, [db.id]: nextOpen }));
		if (!nextOpen) return;
		let schemas = db.schemas;
		if (schemas.length === 0) {
			setLoading(db.id, true);
			try {
				schemas = await onLoadSchemas(db.id);
			} finally {
				setLoading(db.id, false);
			}
		}
		const [schema] = schemas;
		if (schema == null) return;
		if (schema.tables_count > 0) {
			await loadTablesForSchema(schema, db.id);
		}
	};

	const row = ({
		depth,
		id,
		label,
		node,
		hasChildren,
		isOpen,
		selectionState,
		onSelectionChange,
		onToggle,
	}: {
		depth: number;
		id: string;
		label: string;
		/** Which kind of catalog node the row stands for, for its icon. */
		node: DataModels | TableType;
		hasChildren: boolean;
		isOpen: boolean;
		selectionState: SelectionState;
		onSelectionChange: () => void;
		onToggle: () => void | Promise<void>;
	}) => (
		<div
			key={id}
			className={menu ? menuRowClassName : treeRowClassName}
			// In a menu the whole row is the option, as it is in the Objects and Tags
			// menus. The expander and the checkbox answer for themselves, so a
			// click that lands on one of them is theirs and not the row's.
			onClick={
				menu
					? (event) => {
							if ((event.target as HTMLElement).closest('button, input') === null) {
								onSelectionChange();
							}
						}
					: undefined
			}
			style={{ paddingLeft: (menu ? 12 : 8) + depth * 14 }}
		>
			<button
				type="button"
				onClick={() => {
					void onToggle();
				}}
				className={`inline-flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center rounded text-body ${menu ? 'group-hover:text-action-text' : ''}`}
				aria-label={isOpen ? 'Collapse' : 'Expand'}
			>
				{loadingIds[id] ? (
					<Spinner aria-label="Loading" />
				) : hasChildren ? (
					<Icon
						name={isOpen ? IconName.ChevronDown : IconName.ChevronRight}
						className="h-6 w-6"
						aria-hidden
					/>
				) : null}
			</button>
			{singleSelect ? (
				<Radio
					name={selectionName}
					checked={selectionState.checked}
					onChange={onSelectionChange}
				/>
			) : (
				<Checkbox
					checked={selectionState.checked}
					indeterminate={selectionState.indeterminate}
					onChange={onSelectionChange}
					groupHover={menu}
				/>
			)}
			<Hint text={catalogNodeInfo[node].title}>
				<span className="inline-flex shrink-0" aria-hidden>
					<Icon
						name={catalogNodeInfo[node].icon}
						className={`h-6 w-6 text-secondary ${menu ? 'group-hover:text-action-text' : ''}`}
					/>
				</span>
			</Hint>
			<Text text={label} />
		</div>
	);

	const renderTableRow = (table: Table, depth: number) => {
		const tableSelectionState = getSelectionState(table.id, []);
		return (
			<div key={table.id}>
				{row({
					depth,
					id: table.id,
					label: table.name,
					node: getTableType(table.table_type),
					hasChildren: false,
					isOpen: false,
					selectionState: tableSelectionState,
					onSelectionChange: () => toggleSelection(table.id, [], tableSelectionState),
					onToggle: () => toggleTable(table),
				})}
			</div>
		);
	};

	return (
		<div className={framed ? 'rounded-lg border border-divider bg-surface-default/90 p-2' : ''}>
			<div className="max-h-[min(50vh,420px)] overflow-y-auto">
				{databases.map((db) => {
					// Folding a lone schema into its database's row saves a
					// step on the way to the tables. With tables hidden there
					// is no way down to save, and the fold would hide the one
					// schema the caller came to tick. Schemas themselves are
					// not drawn when `showSchemas` is off, so there is nothing
					// to fold into the database row either.
					const isCompactDb = showTableRows && db.num_of_schemas === 1;
					const dbOpen = openIds[db.id] === true;
					const dbDescendantIds = getDatabaseDescendantIds(db);
					const dbSelectionDescendantIds = isCompactDb
						? db.schemas.flatMap((schema) => getSchemaDescendantIds(schema))
						: dbDescendantIds;
					const dbSelectionState = getSelectionState(db.id, dbSelectionDescendantIds);
					return (
						<div key={db.id}>
							{row({
								depth: 0,
								id: db.id,
								label: isCompactDb ? getCompactDatabaseLabel(db) : db.name,
								// A folded row names a path but is still the
								// database's row, and the database is the part
								// of that path the icon can speak for.
								node: DataModels.DB,
								hasChildren: showSchemas
									? isCompactDb
										? hasCompactDatabaseChildren(db)
										: db.num_of_schemas > 0
									: false,
								isOpen: dbOpen,
								selectionState: dbSelectionState,
								onSelectionChange: () =>
									toggleSelection(db.id, dbDescendantIds, dbSelectionState),
								onToggle: () =>
									isCompactDb ? toggleCompactDatabase(db) : toggleDatabase(db),
							})}
							{showSchemas && dbOpen
								? isCompactDb
									? (() => {
											const [schema] = db.schemas;
											if (schema == null) return null;
											if (schema.tables_count > 1) {
												return schema.tables.map((table) =>
													renderTableRow(table, 1),
												);
											}
											return null;
										})()
									: db.schemas.map((schema) => {
											const schemaOpen = openIds[schema.id] === true;
											const schemaDescendantIds =
												getSchemaDescendantIds(schema);
											const schemaSelectionState = getSelectionState(
												schema.id,
												schemaDescendantIds,
											);
											return (
												<div key={schema.id}>
													{row({
														depth: 1,
														id: schema.id,
														label: schema.schema_name,
														node: DataModels.SCHEMA,
														hasChildren:
															showTableRows &&
															schema.tables_count > 0,
														isOpen: schemaOpen,
														selectionState: schemaSelectionState,
														onSelectionChange: () =>
															toggleSelection(
																schema.id,
																schemaDescendantIds,
																schemaSelectionState,
															),
														onToggle: () => toggleSchema(schema),
													})}
													{showTableRows && schemaOpen
														? schema.tables.map((table) =>
																renderTableRow(table, 2),
															)
														: null}
												</div>
											);
										})
								: null}
						</div>
					);
				})}
			</div>
		</div>
	);
};
