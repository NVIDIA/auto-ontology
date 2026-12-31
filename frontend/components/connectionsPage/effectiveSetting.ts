// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConnectionType } from '../../enums/connection';

// What the backend compares, so the form asks for the credential exactly when
// the backend would refuse to reuse the stored one (see `_setting` in the
// connections service): a missing port or HeavyDB protocol is the connector's
// default, and a pasted URL is its host for the connectors that take one.
const DEFAULT_PORTS: Partial<Record<ConnectionType, string>> = {
	[ConnectionType.POSTGRESQL]: '5432',
	[ConnectionType.HOLOGRES]: '80',
	[ConnectionType.REDSHIFT]: '5439',
	[ConnectionType.MYSQL]: '3306',
	[ConnectionType.ORACLE]: '1521',
	[ConnectionType.HEAVYDB]: '6274',
	[ConnectionType.KYUUBI]: '10000',
	[ConnectionType.TRINO]: '8080',
	[ConnectionType.PRESTO]: '8080',
	[ConnectionType.CLICKHOUSE]: '8123',
	[ConnectionType.FABRIC]: '1433',
};
const SCHEME_STRIPPING_TYPES: ReadonlySet<ConnectionType> = new Set([
	ConnectionType.DATABRICKS,
	ConnectionType.KYUUBI,
	ConnectionType.TRINO,
	ConnectionType.FABRIC,
]);

// Connectors whose host can be a pasted endpoint (`host:port`, a URL), which
// carries its own port, so a blank port is not the connector's default there.
const ENDPOINT_IN_HOST_TYPES: ReadonlySet<ConnectionType> = new Set([
	ConnectionType.CLICKHOUSE,
	ConnectionType.FABRIC,
]);

export const effectiveSetting = (
	type: ConnectionType,
	key: string,
	raw: string | undefined,
	host: string | undefined,
): string => {
	let value = (raw ?? '').trim();
	if (type === ConnectionType.PRESTO && key === 'port') {
		// Match parse_presto_endpoint, including the default port of a pasted URL.
		const embedded = host?.trim().match(/:(\d{1,5})\/*$/)?.[1];
		const port = value || embedded;
		if (port) return port.replace(/^0+(?=\d)/, '');
		const scheme = host
			?.trim()
			.match(/^(https?):\/\//i)?.[1]
			.toLowerCase();
		if (scheme === 'https') return '443';
		if (scheme === 'http') return '80';
	}
	if (value === '') {
		if (key === 'port') {
			if (
				ENDPOINT_IN_HOST_TYPES.has(type) &&
				/[:,/]/.test((host ?? '').trim().replace(/\/+$/, ''))
			) {
				return '';
			}
			return DEFAULT_PORTS[type] ?? '';
		}
		if (key === 'protocol' && type === ConnectionType.HEAVYDB) return 'binary';
		if (key === 'sslmode' && type === ConnectionType.HOLOGRES) return 'require';
		if (key === 'ssl_mode' && type === ConnectionType.REDSHIFT) return 'require';
		return '';
	}
	if (key === 'host') {
		value = value.replace(/\/+$/, '');
		if (SCHEME_STRIPPING_TYPES.has(type)) value = value.replace(/^https?:\/\//, '');
	}
	return value;
};
