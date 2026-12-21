// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from 'vitest';
import { TableType } from '../../../enums/datasources';
import { getTableType } from '../../dataPage/get-table-type';
import { dataNodeKind, isSquareKind } from './nodeTypeColors';

it('keeps dynamic tables visible when base tables are hidden', () => {
	const types = ['DYNAMIC TABLE', 'base table', 'view', 'materialized view', null].map(
		getTableType,
	);
	expect(types[0]).toBe(TableType.DYNAMIC_TABLE);
	const kinds = types.map(dataNodeKind);
	expect(kinds.filter((kind) => kind !== 'table')).toEqual([
		'dynamicTable',
		'view',
		'materializedView',
	]);
	expect(kinds.every(isSquareKind)).toBe(true);
});
