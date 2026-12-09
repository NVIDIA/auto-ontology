// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Image from 'next/image';
import { Icon, IconName } from '@/common/icons';
import { ConnectionType, isConnectionType } from '@/enums/connection';

const logoFiles: Record<ConnectionType, string> = {
	[ConnectionType.BIGQUERY]: 'bigquery.png',
	[ConnectionType.CLICKHOUSE]: 'clickhouse.svg',
	[ConnectionType.DATABRICKS]: 'databricks.svg',
	[ConnectionType.DUCKDB]: 'duckdb.png',
	[ConnectionType.FABRIC]: 'fabric.svg',
	[ConnectionType.SQLITE]: 'sqlite.svg',
	[ConnectionType.HEAVYDB]: 'heavydb.png',
	[ConnectionType.KYUUBI]: 'kyuubi.png',
	[ConnectionType.MYSQL]: 'mysql.svg',
	[ConnectionType.ORACLE]: 'oracle.png',
	[ConnectionType.POSTGRESQL]: 'postgresql.svg',
	[ConnectionType.SNOWFLAKE]: 'snowflake.png',
	[ConnectionType.TRINO]: 'trino.png',
};

export const ConnectorLogo = ({
	type,
	size,
	alt = '',
}: {
	type: string;
	size: number;
	alt?: string;
}) => {
	const kind = type === 'postgres' ? ConnectionType.POSTGRESQL : type;
	if (!isConnectionType(kind)) {
		return <Icon name={IconName.Database} width={size} height={size} aria-hidden />;
	}
	return (
		<Image
			src={`/connectors/${logoFiles[kind]}`}
			alt={alt}
			width={size}
			height={size}
			unoptimized
			className="aspect-square shrink-0 object-contain"
		/>
	);
};
