// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConnectionType } from '@/enums/connection';

export type DatabricksConnectionParams = {
	type: ConnectionType.DATABRICKS;
	host: string;
	http_path: string;
	password: string;
	database: string;
	/** Optional ingestion allowlist: only these schemas are ingested. Empty/absent = all. */
	schemas?: string[];
	/**
	 * Single schema to ingest, entered on the form instead of picking from a list.
	 * Verified by the connection test, then sent as `schemas`; never persisted itself.
	 */
	schema?: string;
	/**
	 * Run chat queries as the signed-in user by exchanging their SSO token for a
	 * Databricks token, instead of using the stored access token. Ingestion is
	 * unaffected and always uses the stored token.
	 */
	sso_federation?: boolean;
};

export type PostgresConnectionParams = {
	type: ConnectionType.POSTGRESQL;
	host: string;
	port: string;
	user: string;
	password: string;
	database: string;
	/** Optional ingestion allowlist: only these schemas are ingested. Empty/absent = all. */
	schemas?: string[];
};

export type RedshiftConnectionParams = {
	type: ConnectionType.REDSHIFT;
	host: string;
	port: string;
	user: string;
	password: string;
	database: string;
	/** require (default) or verify-full. */
	ssl_mode?: 'require' | 'verify-full';
	/** Optional ingestion allowlist: only these schemas are ingested. Empty/absent = all. */
	schemas?: string[];
};

export type MySqlConnectionParams = {
	type: ConnectionType.MYSQL;
	host: string;
	port: string;
	user: string;
	password: string;
	database: string;
};

export type MSSQLConnectionParams = {
	type: ConnectionType.MSSQL;
	schemas?: string[];
	host: string;
	port?: string;
	user: string;
	password: string;
	database: string;
};

export type OracleConnectionParams = {
	type: ConnectionType.ORACLE;
	host: string;
	port: string;
	user: string;
	password: string;
	/** The service name; it is also the connection's identity. */
	database: string;
	/** `tcps` for TLS; empty or `tcp` for a plain connection. */
	protocol?: string;
	/** Base64 bytes of an uploaded CA certificate (PEM or DER); tcps only. */
	ssl_ca_file?: string;
	/** Expected server certificate subject DN, when it does not name the host; tcps only. */
	ssl_server_cert_dn?: string;
	/** Optional ingestion allowlist. Empty/absent = only the connecting user's schema. */
	schemas?: string[];
};

export type SnowflakeConnectionParams = {
	type: ConnectionType.SNOWFLAKE;
	account: string;
	warehouse: string;
	user: string;
	/**
	 * Empty when authenticating with `private_key`. Accounts that enforce MFA
	 * reject password sign-in for person users and forbid passwords on service
	 * users, so a key pair is the only credential an unattended service can use.
	 */
	password?: string;
	/** PEM private key for key-pair authentication, used instead of `password`. */
	private_key?: string;
	/** Only required when `private_key` is encrypted. */
	private_key_passphrase?: string;
	database: string;
	/** Optional ingestion allowlist: only these schemas are ingested. Empty/absent = all. */
	schemas?: string[];
};

export type HeavyDBConnectionParams = {
	type: ConnectionType.HEAVYDB;
	host: string;
	port: string;
	user: string;
	password: string;
	database: string;
	protocol: string;
};

export type BigQueryConnectionParams = {
	type: ConnectionType.BIGQUERY;
	/** Unique connection identity, represented by the BigQuery URL path. */
	database: string;
	/** Google Cloud project billed for queries. */
	project: string;
	/** Defaults to service_account for backward compatibility. */
	auth_mode: 'service_account' | 'adc';
	/** Required for service_account; omitted when the backend uses ADC. */
	credentials_json?: string;
	/** Fully qualified project.dataset values available through this connection. */
	datasets: string[];
	/** Optional BigQuery processing location, such as US or EU. */
	location?: string;
};

export type AthenaConnectionParams = {
	type: ConnectionType.ATHENA;
	/** The Athena data catalog. It is also the connection's identity. */
	database: string;
	/** AWS region, such as us-east-1. */
	region: string;
	/** Access key ID. */
	user: string;
	/** Secret access key. */
	password: string;
	/** Session token, for a temporary key pair only. */
	session_token?: string;
	/** Workgroup that runs the queries; `primary` when absent. */
	workgroup?: string;
	/** `s3://` location for query results, when the workgroup does not set one. */
	output_location?: string;
	/** Ingest the workgroup's query history. Off when absent. */
	include_query_history?: boolean;
	/** Optional ingestion allowlist. Empty/absent = every Glue database in the catalog. */
	schemas?: string[];
	/** Single Glue database entered on the form; sent as `schemas`, never persisted itself. */
	schema?: string;
};

export type OdbcConnectionParams = {
	type: ConnectionType.ODBC;
	/** Unique connection identity; becomes the connector's database name. */
	database: string;
	/** An ODBC data source name. Exactly one of `dsn`, `filedsn` and `driver` is set. */
	dsn?: string;
	/** The path of an ODBC File DSN (`FILEDSN=`). */
	filedsn?: string;
	/** An installed ODBC driver name, for a DSN-less connection. */
	driver?: string;
	/** The catalog (qualifier) this connection covers; the driver's default when absent. */
	catalog?: string;
	/** `KEY=VALUE` lines passed to the driver verbatim (never the password). */
	attributes?: string | Record<string, string>;
	user?: string;
	password?: string;
	/** sqlglot dialect override; inferred from the driver's DBMS name when absent. */
	dialect?: string;
	/** Optional ingestion allowlist. Empty/absent = every schema in the catalog. */
	schemas?: string[];
};

/**
 * Ingestion filters offered on every connector, regardless of type.
 *
 * Enforced centrally at catalog extraction rather than per driver, so they
 * behave the same everywhere. Both are regexes matched unanchored and
 * case-sensitively against the unqualified table name; deny wins over allow.
 */
export type TableFilterParams = {
	/** Ingest only tables matching this. Empty/absent = every table. */
	table_allow_regex?: string;
	/** Skip tables matching this, even when the allowlist matches them too. */
	table_deny_regex?: string;
};

/** Structured connection form fields, discriminated by `type`. */
export type ConnectionParams = (
	| DatabricksConnectionParams
	| PostgresConnectionParams
	| RedshiftConnectionParams
	| MySqlConnectionParams
	| MSSQLConnectionParams
	| OracleConnectionParams
	| SnowflakeConnectionParams
	| HeavyDBConnectionParams
	| BigQueryConnectionParams
	| AthenaConnectionParams
	| OdbcConnectionParams
) &
	TableFilterParams;

/** A stored connection returned by the API. */
export type Connection = {
	database_name: string;
	connection: ConnectionParams;
};

/** User-provided fields for testing or creating a connection. */
export type ConnectionInput = ConnectionParams;

/** One entry rendered in the connection schema/database picker step. */
export type SelectableDatabaseItem = {
	name: string;
	available: boolean;
};
