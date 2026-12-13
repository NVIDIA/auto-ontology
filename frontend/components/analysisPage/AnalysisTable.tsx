// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { OwnerLabel } from '@/common/OwnerLabel';
import { Table } from '@/common/Table';
import { findOwner } from '@/lib/owners';
import type { AnalysisItem } from '@/types/analysis';
import type { Owner } from '@/types/owners';
import type { TableColumn } from '@/types/table';

import { AnalysisActionsMenu } from './AnalysisActionsMenu';

type AnalysisTableProps = {
	items: AnalysisItem[];
	owners: Owner[];
	/** "SQL" or "PQL": the name of the code column. */
	codeLabel: string;
	onEdit: (item: AnalysisItem) => void;
	onDelete: (item: AnalysisItem) => void;
};

/** The table view of the analyses: one row each, the code on a single line. */
export const AnalysisTable = ({
	items,
	owners,
	codeLabel,
	onEdit,
	onDelete,
}: AnalysisTableProps) => {
	const columns: TableColumn<AnalysisItem>[] = [
		{
			key: 'name',
			header: 'Name',
			width: 'w-64',
			truncate: true,
			cell: (item) => item.name,
		},
		{
			key: 'description',
			header: 'Description',
			truncate: true,
			cell: (item) => (item.description.trim() !== '' ? item.description : 'None'),
			title: (item) => item.description,
		},
		{
			key: 'code',
			header: codeLabel,
			truncate: true,
			// One line: the statement's own line breaks would clip it to its first row.
			cell: (item) => item.code.replace(/\s+/g, ' ').trim(),
			title: (item) => item.code,
		},
		{
			key: 'createdBy',
			header: 'Created By',
			width: 'w-px',
			nowrap: true,
			cell: (item) => (
				<OwnerLabel
					owner={findOwner(owners, item.createdBy ?? item.ownerId)}
					inheritColor
				/>
			),
		},
		{
			key: 'actions',
			header: '',
			width: 'w-px',
			// Hugs the 24px menu button: the table's 20px side padding would make it 64px wide.
			className: 'px-2!',
			headerClassName: 'px-2!',
			cell: (item) => (
				<AnalysisActionsMenu
					name={item.name}
					onEdit={() => onEdit(item)}
					onDelete={() => onDelete(item)}
				/>
			),
		},
	];
	return <Table layout="auto" columns={columns} rows={items} rowKey={(item) => item.id} />;
};
