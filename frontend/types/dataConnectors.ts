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
};

export type ConnectorCardProps = { database: Database; owners: Owner[] };

export type ConnectorListProps = { databases: Database[]; owners: Owner[] };

export type CardRowProps = { label: string; children: ReactNode };

export type ToolbarIconButtonProps = {
	icon: IconName;
	label: string;
	onClick?: (event: MouseEvent) => void;
	disabled?: boolean;
};

export type CatalogToolbarProps = {
	query: string;
	onQueryChange: (query: string) => void;
	searchLabel: string;
	view: ConnectorView;
	onViewChange: (view: ConnectorView) => void;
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
	onSaveSchema?: (
		schemaId: string,
		patch: SchemaEdit,
	) => Promise<{ error?: boolean; message?: string }>;
	canEditSchema?: CanEditSchema;
};

/** Whether the signed-in user may edit this schema; edit mode leaves the others read-only. */
export type CanEditSchema = (schema: Schema) => boolean;

/** What edit mode can change on a schema. */
export type SchemaEdit = { description?: string; owner_id?: string | null };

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
};

export type StatBoxProps = { icon: IconName; label: string; children: ReactNode };

export type LinkRowProps = { href: string; disabled?: boolean; children: ReactNode };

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
