// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { MouseEvent, ReactNode } from 'react';
import type { IconName } from '@/common/icons';
import type { ConnectorView } from '@/enums/connectorList';
import type { Database } from './datasources';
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
};

export type DatabaseSchemasProps = {
	database: Database;
	owners: Owner[];
	/** Opens the database's detail editor; the Edit button shows only when given. */
	onEdit?: () => void;
};
