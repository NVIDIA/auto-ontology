// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { MouseEvent, ReactNode } from 'react';
import type { IconName } from '@/common/icons';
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
