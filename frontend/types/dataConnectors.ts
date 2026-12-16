// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { MouseEvent, ReactNode } from 'react';
import type { IconName } from '@/common/icons';
import type { ConnectorView } from '@/enums/connectorList';
import type { Database, Schema, Table } from './datasources';
import type { Owner } from './owners';
import type { TagChip } from './tags';

export type DataConnectorCardsProps = {
	databases: Database[];
	owners: Owner[];
	/** Saves one connector's edit-mode changes; without it the page has no Edit button. */
	onSaveDatabase?: (
		databaseId: string,
		patch: ConnectorEdit,
	) => Promise<{ error?: boolean; message?: string }>;
	/** Whether the signed-in user may edit this connector; edit mode leaves the others read-only. */
	canEditDatabase?: (database: Database) => boolean;
};

/** What edit mode can change on a connector. */
export type ConnectorEdit = { owner_id?: string | null };

export type ConnectorCardProps = {
	database: Database;
	owners: Owner[];
	/** Edit mode: a read-only card stays put, so leaving does not drop another card's draft. */
	disabled?: boolean;
};

/** One connector in edit mode: the owner can change. */
export type ConnectorEditCardProps = {
	database: Database;
	owners: Owner[];
	draft: ConnectorEdit;
	onChange: (patch: ConnectorEdit) => void;
	/** True while a save is pending, so a change cannot slip in behind it. */
	disabled: boolean;
};

export type ConnectorListProps = {
	databases: Database[];
	owners: Owner[];
	/** Present in edit mode: owners become dropdowns for the connectors the user may edit. */
	edit?: {
		drafts: Record<string, ConnectorEdit>;
		canEdit: (database: Database) => boolean;
		disabled: boolean;
		onChange: (database: Database, patch: ConnectorEdit) => void;
	};
};

export type CardRowProps = { label: string; children: ReactNode };

export type ToolbarIconButtonProps = {
	icon: IconName;
	label: string;
	onClick?: (event: MouseEvent) => void;
	disabled?: boolean;
};

export type CatalogToolbarProps = {
	/** The page title shown above the search row, on the top-level list only. */
	title?: { icon: IconName; label: string; back?: { href: string; label: string } };
	query: string;
	onQueryChange: (query: string) => void;
	searchLabel: string;
	/** What the empty box says, e.g. "Search Data…". */
	searchPlaceholder: string;
	view: ConnectorView;
	onViewChange: (view: ConnectorView) => void;
	/** The sort-by button beside the search box, when the list can be sorted. */
	sortControl?: ReactNode;
	/** Shows the Download button when given. */
	onDownload?: () => void;
	downloadDisabled?: boolean;
	/** Shows the Edit button when given. */
	onEdit?: () => void;
	/** Edit mode: Discard and Save replace Edit, and the view switch is off. */
	editing?: { onDiscard: () => void; onSave: () => void; saving: boolean; canSave: boolean };
};

export type DatabaseSchemasProps = {
	database: Database;
	owners: Owner[];
	/** Saves one schema's edits; the Edit button shows only when this is given. */
	onSaveSchema?: (schemaId: string, patch: SchemaEdit) => Promise<SchemaSaveResult>;
	canEditSchema?: CanEditSchema;
};

/** Whether the signed-in user may edit this schema; edit mode leaves the others read-only. */
export type CanEditSchema = (schema: Schema) => boolean;

/** What edit mode can change on a schema. */
export type SchemaEdit = {
	description?: string;
	owner_id?: string | null;
	tags?: TagChip[];
};

export type SchemaSaveResult = {
	error: boolean;
	message?: string;
	/** The last known server tags, including any writes that landed before a failure. */
	tags?: TagChip[];
};

/** One schema as a read-only card. */
export type SchemaCardProps = {
	databaseId: string;
	schema: Schema;
	owners: Owner[];
	/** Edit mode: a read-only card stays put, so leaving does not drop another card's draft. */
	disabled?: boolean;
};

/** One schema in edit mode: the description and owner can change. */
export type SchemaEditCardProps = {
	schema: Schema;
	owners: Owner[];
	draft: SchemaEdit;
	onChange: (patch: SchemaEdit) => void;
	/** True while a save is pending, so a change cannot slip in behind it. */
	disabled: boolean;
	/** Told when a new tag starts or finishes being created, so Save can wait for it. */
	onCreatingTag?: (creating: boolean) => void;
	/** A tag finished being created: append it to the schema's current draft. */
	onTagCreated: (tag: TagChip) => void;
	/** The current edit session, so a tag created for one that has ended is not staged. */
	getSession: () => number;
};

/** The list layout: one row per schema, same fields as the card. */
export type SchemaListProps = {
	databaseId: string;
	schemas: Schema[];
	owners: Owner[];
	/** Set in edit mode: the drafts and how to change one; the list stays a list. */
	edit?: {
		drafts: Record<string, SchemaEdit>;
		canEdit: (schema: Schema) => boolean;
		onChange: (schema: Schema, patch: SchemaEdit) => void;
		disabled: boolean;
	};
};

/** The pencil beside a table's tags: opens the tag picker, which edits the card's draft. */
export type TableTagsEditorProps = {
	tableId: string;
	tags: TagChip[];
	onChange: (tags: TagChip[]) => void;
	disabled: boolean;
};

/** What the page shares with its tag editors so a tag made mid-edit lands on the right draft. */
export type TagCreationContextValue = {
	track: (delta: number, session: number) => void;
	/** Which edit session is open, as a number that changes each time one starts or ends. */
	session: () => number;
	/** Puts a tag on a table's draft, whatever that draft holds by now. */
	addTag: (tableId: string, tag: TagChip) => void;
};

/** What edit mode can change on a table: its owner, and (in the card view) its description. */
export type TableEdit = {
	owner_id?: string | null;
	description?: string;
	/** The tags the table is to end up with. */
	tags?: TagChip[];
};

export type SchemaTablesProps = {
	database: Database;
	schema: Schema;
	owners: Owner[];
	/** Saves one table's edits; the Edit button shows only when this is given. */
	onSaveTable?: (table: Table, edit: TableEdit) => Promise<TableSaveResult>;
	/** Whether the signed-in user may edit this table; edit mode leaves the others read-only. */
	canEditTable?: (table: Table) => boolean;
	/** Saves the schema's own tags from edit mode; the schema's tags row is editable only when this is given. */
	onSaveSchemaTags?: (schema: Schema, tags: TagChip[]) => Promise<SchemaSaveResult>;
	/** Whether the signed-in user may edit the schema's own tags. */
	canEditSchemaTags?: boolean;
};

export type StatBoxProps = { icon: IconName; label: string; children: ReactNode };

/** What saving one table reports back: the error, and what it did write before failing. */
export type TableSaveResult = {
	error?: boolean;
	message?: string;
	/** The tags the table carries after the save, which a failed one may have left half applied. */
	tags?: TagChip[];
	/** The other fields a failed save did write (its description or owner), which the server keeps. */
	applied?: Omit<TableEdit, 'tags'>;
};

export type TableCardProps = {
	href: string;
	table: Table;
	owners: Owner[];
	/** Keeps the card from navigating, while edit mode holds changes that leaving would lose. */
	blockNavigation?: boolean;
};

export type TableEditCardProps = {
	table: Table;
	owners: Owner[];
	draft: TableEdit;
	onChange: (patch: TableEdit) => void;
	/** True while a save is pending, so a change cannot slip in behind it. */
	disabled: boolean;
};

export type TableListProps = {
	databaseId: string;
	schemaId: string;
	tables: Table[];
	owners: Owner[];
	/** Set in edit mode: the drafts and how to change one. */
	edit?: {
		drafts: Record<string, TableEdit>;
		canEdit: (table: Table) => boolean;
		onChange: (table: Table, patch: TableEdit) => void;
		disabled: boolean;
	};
};
