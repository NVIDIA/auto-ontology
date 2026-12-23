// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { IconName } from '@/common/icons';

const INTEGER = new Set(['int', 'integer', 'bigint', 'smallint', 'tinyint', 'mediumint', 'serial']);
const DECIMAL = new Set([
	'numeric',
	'decimal',
	'number',
	'real',
	'float',
	'double',
	'precision',
	'money',
]);
const DATE = new Set(['date', 'time', 'timestamp', 'timestamptz', 'datetime', 'interval']);
const BOOLEAN = new Set(['boolean', 'bool', 'bit']);
const BINARY = new Set(['bytea', 'binary', 'varbinary', 'blob']);
const GEOSPATIAL = new Set(['geometry', 'geography', 'point', 'polygon']);
const SEMI_STRUCTURED = new Set(['json', 'jsonb', 'xml', 'variant', 'object', 'array', 'hstore']);
const STRING = new Set([
	'char',
	'character',
	'varchar',
	'nchar',
	'nvarchar',
	'text',
	'ntext',
	'string',
	'citext',
	'uuid',
	'enum',
]);

/**
 * The design system's icon for a column's SQL type.
 *
 * Type names are read token by token, as in `column-types`, so `interval` is
 * not an `int` and `character varying` still resolves. Anything the design
 * system has no family for gets its "Other" icon.
 */
export const columnTypeIcon = (dataType: string | null | undefined): IconName => {
	const tokens = (dataType ?? '').toLowerCase().match(/[a-z][a-z0-9_]*/g) ?? [];
	const has = (kinds: ReadonlySet<string>) => tokens.some((token) => kinds.has(token));
	// Date first: `timestamp without time zone` carries no other family's token,
	// but a name like `time with time zone` would otherwise be a near miss.
	if (has(DATE)) return IconName.Date;
	if (has(SEMI_STRUCTURED)) return IconName.TypeSemiStructured;
	if (has(GEOSPATIAL)) return IconName.TypeGeospatial;
	if (has(BINARY)) return IconName.TypeBinary;
	if (has(BOOLEAN)) return IconName.TypeBoolean;
	if (has(INTEGER)) return IconName.TypeInteger;
	if (has(DECIMAL)) return IconName.TypeDecimal;
	if (has(STRING)) return IconName.TypeString;
	return IconName.TypeOther;
};
