// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { MouseEvent, ReactNode } from 'react';
import type { IconName } from '@/common/icons';
import type { ConnectorView } from '@/enums/connectorList';
import type { Database, Schema, Table } from './datasources';
import type { TagChip } from './tags';
import type { Owner } from './owners';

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
	onDownload: () => void;
	downloadDisabled: boolean;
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

/** What edit mode can change on a table: its owner and its tags. */
export type TableEdit = { owner_id?: string | null; tags?: TagChip[] };

export type SchemaTablesProps = {
	database: Database;
	schema: Schema;
	owners: Owner[];
	/** Saves one table's edits; the Edit button shows only when this is given. */
	onSaveTable?: (table: Table, edit: TableEdit) => Promise<{ error?: boolean; message?: string }>;
	/** Whether the signed-in user may edit this table; edit mode leaves the others read-only. */
	canEditTable?: (table: Table) => boolean;
};
