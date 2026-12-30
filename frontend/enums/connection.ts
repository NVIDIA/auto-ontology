// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Connector kinds supported in the new-connection wizard. */
export enum ConnectionType {
	DATABRICKS = 'databricks',
	POSTGRESQL = 'postgresql',
	HOLOGRES = 'hologres',
	REDSHIFT = 'redshift',
	MYSQL = 'mysql',
	ORACLE = 'oracle',
	SNOWFLAKE = 'snowflake',
	HEAVYDB = 'heavydb',
	KYUUBI = 'kyuubi',
	TRINO = 'trino',
	PRESTO = 'presto',
	CLICKHOUSE = 'clickhouse',
	BIGQUERY = 'bigquery',
	FABRIC = 'fabric',
	ATHENA = 'athena',
	ODBC = 'odbc',
}

export const connectionDisplayName: Record<ConnectionType, string> = {
	[ConnectionType.DATABRICKS]: 'Databricks',
	[ConnectionType.POSTGRESQL]: 'PostgreSQL',
	[ConnectionType.HOLOGRES]: 'Hologres',
	[ConnectionType.REDSHIFT]: 'Amazon Redshift',
	[ConnectionType.MYSQL]: 'MySQL',
	[ConnectionType.ORACLE]: 'Oracle',
	[ConnectionType.SNOWFLAKE]: 'Snowflake',
	[ConnectionType.HEAVYDB]: 'HeavyDB',
	[ConnectionType.KYUUBI]: 'Apache Kyuubi',
	[ConnectionType.TRINO]: 'Trino',
	[ConnectionType.PRESTO]: 'PrestoDB',
	[ConnectionType.CLICKHOUSE]: 'ClickHouse',
	[ConnectionType.BIGQUERY]: 'BigQuery',
	[ConnectionType.FABRIC]: 'Microsoft Fabric',
	[ConnectionType.ATHENA]: 'Amazon Athena',
	[ConnectionType.ODBC]: 'ODBC',
};

export const isConnectionType = (value: string | null | undefined): value is ConnectionType =>
	typeof value === 'string' && (Object.values(ConnectionType) as string[]).includes(value);

export type ConnectionFieldKey =
	| 'host'
	| 'http_path'
	| 'port'
	| 'account'
	| 'warehouse'
	| 'user'
	| 'password'
	| 'private_key'
	| 'private_key_passphrase'
	| 'database'
	| 'protocol'
	| 'ssa_url'
	| 'truststore'
	| 'truststore_file'
	| 'truststore_password'
	| 'ssl_ca_file'
	| 'ssl_server_cert_dn'
	| 'ssl_mode'
	| 'sslmode'
	| 'schema'
	| 'http_scheme'
	| 'sso_federation'
	| 'auth_mode'
	| 'credentials_json'
	| 'project'
	| 'datasets'
	| 'location'
	| 'tenant_id'
	| 'dsn'
	| 'filedsn'
	| 'catalog'
	| 'driver'
	| 'attributes'
	| 'dialect'
	| 'token_auth'
	| 'include_query_history'
	| 'include_foreign_tables'
	| 'region'
	| 'workgroup'
	| 'output_location'
	| 'session_token'
	| 'table_allow_regex'
	| 'table_deny_regex';

export type ConnectionFieldOption = {
	value: string;
	label: string;
};

export type ConnectionField = {
	key: ConnectionFieldKey;
	label: string;
	placeholder?: string;
	/** Initial value used for new connections when the user has not changed it. */
	defaultValue?: string;
	/** Render this field as a select instead of a free-form text input. */
	options?: ConnectionFieldOption[];
	/** Only show and require this field when another field has this value. */
	visibleWhen?: { key: ConnectionFieldKey; value: string };
	secret?: boolean;
	/** Optional fields are not required to enable Test/Create. */
	optional?: boolean;
	/** Sent with the connection test only; stripped before the connection is created. */
	testOnly?: boolean;
	/** Rendered as a checkbox and sent as a boolean rather than a string. */
	boolean?: boolean;
	/** Rendered as a textarea. Needed for pasted PEM keys, which span many lines. */
	multiline?: boolean;
	/** Rendered as a file picker; the value is the file's base64-encoded bytes. */
	file?: boolean;
	/** `accept` attribute for a file field. */
	fileAccept?: string;
	/** Helper text shown under the field. */
	hint?: string;
};

/**
 * Fields where supplying any one satisfies the requirement, so none of them can
 * be marked required on its own.
 *
 * Snowflake accounts that enforce MFA reject password sign-in for person users
 * and forbid passwords on service users, leaving a key pair as the only usable
 * credential. Accounts without that enforcement still take a password, so the
 * form has to accept either.
 */
export const CONNECTION_EITHER_FIELDS: Partial<Record<ConnectionType, ConnectionFieldKey[]>> = {
	[ConnectionType.SNOWFLAKE]: ['password', 'private_key'],
	// A connection names an ODBC data source, a file DSN or a driver; the backend rejects more than one.
	[ConnectionType.ODBC]: ['dsn', 'filedsn', 'driver'],
};

const prestoFamilyFields = (host: string, portHint?: string): ConnectionField[] => [
	{ key: 'host', label: 'Host', placeholder: host },
	{ key: 'port', label: 'Port', placeholder: '8080', hint: portHint, optional: true },
	{
		key: 'user',
		label: 'User',
		placeholder: 'analyst',
		hint: 'On an unauthenticated cluster this is only the identity recorded against the query.',
	},
	{
		key: 'password',
		label: 'Password',
		secret: true,
		optional: true,
		hint: 'Leave empty for an unauthenticated cluster. A password switches the connection to HTTPS, which is required for password authentication.',
	},
	{ key: 'database', label: 'Catalog', placeholder: 'hive' },
	{
		key: 'schema',
		label: 'Schema',
		placeholder: 'Leave Empty to Choose from a List',
		hint: 'Ingest only this schema. Leave empty to pick schemas from a list instead.',
		optional: true,
	},
];

/** Form fields rendered per connector type. `database` is the connection identity. */
export const CONNECTION_FIELDS: Record<ConnectionType, ConnectionField[]> = {
	[ConnectionType.DATABRICKS]: [
		{
			key: 'host',
			label: 'Server Hostname',
			placeholder: 'dbc-a1b2345c-d6e7.cloud.databricks.com',
		},
		{
			key: 'http_path',
			label: 'HTTP Path',
			placeholder: '/sql/1.0/warehouses/a1b234c567d8e9fa',
		},
		{ key: 'password', label: 'Access Token', secret: true },
		{ key: 'database', label: 'Catalog', placeholder: 'main' },
		{
			key: 'schema',
			label: 'Schema',
			placeholder: 'Leave Empty to Choose from a List',
			hint: 'Ingest only this schema. The connection test verifies it exists, and the schema selection step is skipped. Leave empty to pick schemas from a list instead.',
			optional: true,
			testOnly: true,
		},
		{
			key: 'sso_federation',
			label: 'Authenticate as Signed-In User (SSO)',
			hint: 'Chat queries run with the signed-in user’s own Databricks privileges instead of the access token above. Requires a Databricks federation policy trusting your SSO issuer. Ingestion always uses the access token.',
			optional: true,
			boolean: true,
		},
	],
	[ConnectionType.HOLOGRES]: [
		{ key: 'host', label: 'Host', placeholder: 'Instance endpoint' },
		{ key: 'port', label: 'Port', defaultValue: '80' },
		{
			key: 'sslmode',
			label: 'SSL Mode',
			defaultValue: 'require',
			options: [
				{ value: 'require', label: 'Require (encrypted)' },
				{ value: 'verify-ca', label: 'Verify CA' },
				{ value: 'verify-full', label: 'Verify full (CA and host name)' },
			],
			hint: 'Enable SSL on the instance. Verification needs the Hologres CA on the server. Verify full also checks the endpoint host name.',
		},
		{ key: 'user', label: 'User' },
		{ key: 'password', label: 'Password', secret: true },
		{ key: 'database', label: 'Database' },
		{
			key: 'schema',
			label: 'Schema',
			placeholder: 'Leave Empty to Choose from a List',
			optional: true,
		},
		{
			key: 'include_query_history',
			label: 'Ingest Query History',
			optional: true,
			boolean: true,
			defaultValue: 'true',
			hint: 'Use frequent SELECT templates from the last 24 hours. Literal values and comments are removed.',
		},
		{
			key: 'include_foreign_tables',
			label: 'Include Foreign Tables',
			optional: true,
			boolean: true,
			hint: 'Profiling and queries can read upstream data and incur charges. The account needs access to the external source.',
		},
	],
	[ConnectionType.POSTGRESQL]: [
		{ key: 'host', label: 'Host', placeholder: 'localhost' },
		{ key: 'port', label: 'Port', placeholder: '5432' },
		{ key: 'user', label: 'User', placeholder: 'postgres' },
		{ key: 'password', label: 'Password', secret: true },
		{ key: 'database', label: 'Database', placeholder: 'my_database' },
	],
	[ConnectionType.REDSHIFT]: [
		{
			key: 'host',
			label: 'Host',
			placeholder: '<cluster>.<id>.<region>.redshift.amazonaws.com',
			hint: 'The cluster or Serverless workgroup endpoint, without the port.',
		},
		{ key: 'port', label: 'Port', placeholder: '5439', optional: true },
		{ key: 'user', label: 'User' },
		{ key: 'password', label: 'Password', secret: true },
		{ key: 'database', label: 'Database', placeholder: 'dev' },
		{
			key: 'ssl_mode',
			label: 'SSL Mode',
			defaultValue: 'require',
			options: [
				{ value: 'require', label: 'Require (encrypted)' },
				{ value: 'verify-full', label: 'Verify full (CA and host name)' },
			],
			hint: 'Verify full needs the cluster endpoint as Host; a private IP or VPC endpoint fails host-name checks.',
		},
	],
	[ConnectionType.MYSQL]: [
		{ key: 'host', label: 'Host', placeholder: 'localhost' },
		{ key: 'port', label: 'Port', placeholder: '3306', optional: true },
		{ key: 'user', label: 'User', placeholder: 'root' },
		{ key: 'password', label: 'Password', secret: true },
		{ key: 'database', label: 'Database', placeholder: 'my_database' },
	],
	[ConnectionType.ORACLE]: [
		{ key: 'host', label: 'Host', placeholder: 'localhost' },
		{ key: 'port', label: 'Port', placeholder: '1521', optional: true },
		{
			key: 'user',
			label: 'User',
			placeholder: 'hr',
			hint: 'Only this user’s own schema is ingested unless you pick other schemas in the next step.',
		},
		{ key: 'password', label: 'Password', secret: true },
		{
			key: 'database',
			label: 'Service Name',
			placeholder: 'FREEPDB1',
			hint: 'The service name of the database or pluggable database, not a SID. Requires Oracle Database 12.1 or later.',
		},
		{
			key: 'protocol',
			label: 'Protocol',
			placeholder: 'tcp',
			optional: true,
			hint: 'Set tcps to connect over TLS. The server certificate is always verified, and a TLS connection that fails verification fails rather than falling back to tcp.',
		},
		{
			key: 'ssl_ca_file',
			label: 'CA Certificate (PEM or DER)',
			file: true,
			fileAccept: '.pem,.crt,.cer,.der',
			optional: true,
			hint: 'Only with tcps. Upload the CA that signed the server certificate when it is not publicly trusted. Leave empty to use the system trust store.',
		},
		{
			key: 'ssl_server_cert_dn',
			label: 'Server Certificate DN',
			placeholder: 'CN=db.example.com,O=Example',
			optional: true,
			hint: 'Only with tcps, when the certificate does not name the host you connect to. The certificate subject must then match this DN exactly.',
		},
	],
	[ConnectionType.SNOWFLAKE]: [
		{ key: 'account', label: 'Account', placeholder: 'xy12345.us-east-1' },
		{ key: 'warehouse', label: 'Warehouse', placeholder: 'COMPUTE_WH' },
		{ key: 'user', label: 'User' },
		{
			key: 'password',
			label: 'Password',
			secret: true,
			optional: true,
			hint: 'Leave empty and paste a private key below if the account enforces MFA, which blocks password sign-in for unattended services.',
		},
		{
			key: 'private_key',
			label: 'Private Key (PEM)',
			placeholder: '-----BEGIN PRIVATE KEY-----',
			secret: true,
			optional: true,
			multiline: true,
			hint: 'Key-pair authentication. Paste the full PEM for a key registered on the Snowflake user. Used instead of a password.',
		},
		{
			key: 'private_key_passphrase',
			label: 'Private Key Passphrase',
			secret: true,
			optional: true,
			hint: 'Only needed if the private key above is encrypted.',
		},
		{ key: 'database', label: 'Database', placeholder: 'MY_DATABASE' },
	],
	[ConnectionType.HEAVYDB]: [
		{ key: 'host', label: 'Host', placeholder: 'localhost' },
		{ key: 'port', label: 'Port', placeholder: '6274', optional: true },
		{ key: 'user', label: 'User', placeholder: 'admin' },
		{ key: 'password', label: 'Password', secret: true },
		{ key: 'database', label: 'Database', placeholder: 'heavyai' },
		{ key: 'protocol', label: 'Protocol', placeholder: 'binary', optional: true },
	],
	[ConnectionType.KYUUBI]: [
		{ key: 'host', label: 'Host' },
		{ key: 'port', label: 'Port', optional: true },
		{
			key: 'user',
			label: 'Generate Token Client ID',
			hint: 'The SSA client ID for a service account, or your account name when using a pasted token.',
		},
		{
			key: 'password',
			label: 'Generate Token Client Secret',
			secret: true,
			hint: 'The SSA client secret when a token URL is set below, otherwise a JWT copied from the data platform profile page.',
		},
		{
			key: 'ssa_url',
			label: 'Generate Token URL',
			optional: true,
			hint: 'Enables service-account auth. Tokens expire hourly, so this lets the connector mint fresh ones instead of failing after an hour.',
		},
		{ key: 'database', label: 'Catalog' },
		{
			key: 'truststore_file',
			label: 'Truststore (JKS)',
			file: true,
			fileAccept: '.jks,.keystore,.truststore',
			optional: true,
			hint: 'Upload the CA truststore. Needed when the server does not already trust the internal CA.',
		},
		{
			key: 'truststore_password',
			label: 'Truststore Password',
			secret: true,
			optional: true,
		},
	],
	[ConnectionType.TRINO]: prestoFamilyFields('trino.example.com'),
	[ConnectionType.PRESTO]: [
		...prestoFamilyFields(
			'presto.example.com',
			'Leave empty to use the pasted port, or the default: 8080 for bare hosts, 443 for HTTPS, 80 for HTTP.',
		),
		{
			key: 'http_scheme',
			label: 'HTTP Scheme',
			placeholder: 'http or https',
			hint: 'Leave empty to use a pasted URL scheme, or infer HTTPS from a password or port 443 or 8443.',
			optional: true,
		},
		{
			key: 'ssl_ca_file',
			label: 'TLS CA Bundle',
			placeholder: '/path/to/ca.pem',
			hint: 'Optional path to a PEM CA bundle on the Auto Ontology server.',
			optional: true,
		},
	],
	[ConnectionType.CLICKHOUSE]: [
		{
			key: 'host',
			label: 'Host',
			placeholder: 'clickhouse.example.com',
			hint: 'A pasted ClickHouse Cloud endpoint may include https://; the scheme is kept as the transport.',
		},
		{
			key: 'port',
			label: 'Port',
			placeholder: '8123',
			optional: true,
			hint: 'The HTTP interface: 8123 by default, 8443 on ClickHouse Cloud.',
		},
		{
			key: 'user',
			label: 'User',
			placeholder: 'default',
			optional: true,
			hint: 'Leave empty to connect as the server default user.',
		},
		{ key: 'password', label: 'Password', secret: true, optional: true },
		{
			key: 'database',
			label: 'Database',
			placeholder: 'analytics',
			hint: 'ClickHouse has no schema below the database, so one connection covers one database. Add a second connection for a second database.',
		},
		{
			key: 'http_scheme',
			label: 'Protocol',
			placeholder: 'http',
			optional: true,
			hint: 'Leave empty to infer from the port: https on 443 and 8443, http otherwise. Set https explicitly for a TLS listener on any other port — unlike Trino, a password alone does not imply TLS here.',
		},
	],
	[ConnectionType.BIGQUERY]: [
		{
			key: 'database',
			label: 'Connection Name',
			placeholder: 'austin',
			hint: 'Unique name used to identify and route this connection.',
		},
		{
			key: 'project',
			label: 'Billing Project',
			placeholder: 'my-gcp-project',
			hint: 'Google Cloud project billed for BigQuery queries.',
		},
		{
			key: 'auth_mode',
			label: 'Authentication',
			defaultValue: 'service_account',
			options: [
				{ value: 'service_account', label: 'Service Account Key' },
				{ value: 'adc', label: 'Application Default Credentials (ADC)' },
			],
			hint: 'ADC uses the identity of the backend process, container, or pod—not the browser user.',
		},
		{
			key: 'credentials_json',
			label: 'Service Account JSON',
			placeholder: '{\n  "type": "service_account",\n  ...\n}',
			secret: true,
			multiline: true,
			visibleWhen: { key: 'auth_mode', value: 'service_account' },
			hint: 'Paste the full JSON key for a dedicated service account.',
		},
		{
			key: 'datasets',
			label: 'Datasets',
			placeholder: 'bigquery-public-data.austin_311\nbigquery-public-data.austin_crime',
			multiline: true,
			hint: 'One fully qualified project.dataset per line. Commas are also accepted.',
		},
		{
			key: 'location',
			label: 'Location',
			placeholder: 'US',
			optional: true,
			hint: 'Optional BigQuery processing location, for example US or EU.',
		},
	],
	[ConnectionType.FABRIC]: [
		{
			key: 'host',
			label: 'SQL Endpoint',
			placeholder: '<workspace>.datawarehouse.fabric.microsoft.com',
			hint: 'The SQL connection string from the warehouse or lakehouse settings. Uses TLS.',
		},
		{
			key: 'port',
			label: 'Port',
			placeholder: '1433',
			optional: true,
			hint: 'Leave empty to use the port in the SQL endpoint, or 1433 if none is specified.',
		},
		{
			key: 'user',
			label: 'Client ID',
			hint: 'The application (client) ID of an Entra ID service principal with the Viewer role on the workspace.',
		},
		{ key: 'password', label: 'Client Secret', secret: true },
		{
			key: 'database',
			label: 'Warehouse or Lakehouse',
			placeholder: 'sales_warehouse',
		},
		{
			key: 'tenant_id',
			label: 'Tenant ID',
			visibleWhen: { key: 'token_auth', value: 'true' },
			hint: 'The Entra ID directory (tenant) ID. Required only when fetching the token in process.',
		},
		{
			key: 'token_auth',
			label: 'Fetch Entra Token in Process',
			defaultValue: 'true',
			optional: true,
			boolean: true,
			hint: 'Acquire the access token with azure-identity and pass it to the driver, instead of letting the ODBC driver sign in as the service principal.',
		},
		{
			key: 'include_query_history',
			label: 'Ingest Query History',
			optional: true,
			boolean: true,
			hint: 'Off by default. Query Insights can include other users’ SQL and sensitive literal values, which are stored in the catalog and used in embeddings. Schema and table filters do not restrict this history.',
		},
		{
			key: 'schema',
			label: 'Schema',
			placeholder: 'Leave Empty to Choose from a List',
			hint: 'Ingest only this schema. Leave empty to pick schemas from a list instead.',
			optional: true,
		},
	],
	[ConnectionType.ATHENA]: [
		{
			key: 'region',
			label: 'AWS Region',
			placeholder: 'us-east-1',
		},
		{
			key: 'database',
			label: 'Data Catalog',
			defaultValue: 'AwsDataCatalog',
			hint: 'The Athena data catalog to read. It is also the name of this connection, so two connections cannot share one.',
		},
		{
			key: 'user',
			label: 'Access Key ID',
			placeholder: 'AKIA…',
			hint: 'An IAM access key allowed to run Athena queries and read the Glue Data Catalog and the data in S3. A saved connection never uses the server’s own AWS identity.',
		},
		{ key: 'password', label: 'Secret Access Key', secret: true },
		{
			key: 'session_token',
			label: 'Session Token',
			secret: true,
			optional: true,
			hint: 'Only for temporary credentials, whose access key ID starts with ASIA. Entering a new secret access key without a token clears the stored one.',
		},
		{
			key: 'workgroup',
			label: 'Workgroup',
			placeholder: 'primary',
			optional: true,
			hint: 'Runs the queries. Athena bills by bytes scanned, so use a dedicated workgroup with a per-query data usage limit.',
		},
		{
			key: 'output_location',
			label: 'Query Result Location',
			placeholder: 's3://my-bucket/athena/',
			optional: true,
			hint: 'Leave empty when the workgroup sets its own location or uses Athena-managed query results.',
		},
		{
			key: 'include_query_history',
			label: 'Ingest Query History',
			optional: true,
			boolean: true,
			hint: 'Off by default. A workgroup’s history can include other users’ SQL and sensitive literal values, which are stored in the catalog and used in embeddings. Schema and table filters do not reliably restrict this history.',
		},
		{
			key: 'schema',
			label: 'Schema',
			placeholder: 'Leave Empty to Choose from a List',
			hint: 'Ingest only this Glue database. Leave empty to pick databases from a list instead.',
			optional: true,
		},
	],
	[ConnectionType.ODBC]: [
		{
			key: 'database',
			label: 'Connection Name',
			placeholder: 'local_virtuoso',
			hint: 'Unique name used to identify and route this connection. Any ODBC driver works: tables, columns, keys and the SQL dialect are read from the driver itself.',
		},
		{
			key: 'dsn',
			label: 'Data Source Name (DSN)',
			placeholder: 'LocalVirtuoso',
			hint: 'A User or System DSN configured in the ODBC manager (odbc.ini) on the machine running the backend. Give one of DSN, File DSN or driver.',
			optional: true,
		},
		{
			key: 'filedsn',
			label: 'File DSN',
			placeholder: '/path/to/source.dsn',
			hint: 'The path of a .dsn file on the machine running the backend. Not every driver manager reads File DSNs.',
			optional: true,
		},
		{
			key: 'driver',
			label: 'Driver',
			placeholder: 'OpenLink Virtuoso ODBC Driver (Unicode)',
			hint: 'The installed ODBC driver name, for a DSN-less connection. Pair it with the attributes below.',
			optional: true,
		},
		{
			key: 'attributes',
			label: 'Driver Attributes',
			placeholder: 'Server=db.example.com\nPort=1111\nDatabase=Demo',
			multiline: true,
			optional: true,
			hint: 'One KEY=VALUE per line, passed to the driver as written; the keywords differ per driver. Put the password in the field below, not here.',
		},
		{
			key: 'catalog',
			label: 'Catalog (Qualifier)',
			placeholder: 'Leave Empty to Use the Driver’s Default',
			optional: true,
			hint: 'A connection covers one catalog, addressed as catalog.schema.table. Engines with several catalogs, such as Virtuoso qualifiers, need one connection each. Schema names repeat across catalogs, so this is what tells them apart.',
		},
		{
			key: 'schema',
			label: 'Schema',
			placeholder: 'Leave Empty to Choose from a List',
			optional: true,
			hint: 'Ingest only this schema. Leave empty to pick schemas from a list instead.',
		},
		{ key: 'user', label: 'User', optional: true },
		{ key: 'password', label: 'Password', secret: true, optional: true },
		{
			key: 'dialect',
			label: 'SQL Dialect',
			placeholder: 'Leave Empty to Detect from the Driver',
			optional: true,
			hint: 'A sqlglot dialect name such as postgres, mysql, tsql or oracle. Override only when the engine reported by the driver is not recognized.',
		},
	],
};

/**
 * Fields offered for every connector, appended after the type-specific ones.
 *
 * Kept separate rather than copied into every list: they are enforced
 * centrally at catalog extraction (`auto_ontology/catalog/table_filter.py`), so
 * every connector honours them identically and none may drift.
 */
export const COMMON_CONNECTION_FIELDS: ConnectionField[] = [
	{
		key: 'table_allow_regex',
		label: 'Table Allowlist (Regex)',
		placeholder: 'Leave Empty to Ingest Every Table',
		optional: true,
		hint: 'Ingest only tables whose name matches. Unanchored and case-sensitive, so "fact_" matches "fact_sales"; anchor with ^ and $ for an exact name.',
	},
	{
		key: 'table_deny_regex',
		label: 'Table Denylist (Regex)',
		placeholder: 'Leave Empty to Exclude Nothing',
		optional: true,
		hint: 'Skip tables whose name matches, even if the allowlist also matches them. Use this for relations the warehouse lists but cannot actually read, such as a broken Distributed table or a Kafka queue.',
	},
];

/** Form fields for a connector: its own, plus the ones shared by all of them. */
export const connectionFieldsFor = (type: ConnectionType): ConnectionField[] => [
	...CONNECTION_FIELDS[type],
	...COMMON_CONNECTION_FIELDS,
];

export const connectionFieldIsVisible = (
	type: ConnectionType,
	field: ConnectionField,
	values: Partial<Record<ConnectionFieldKey, string>>,
): boolean =>
	field.visibleWhen == null ||
	(values[field.visibleWhen.key] ??
		CONNECTION_FIELDS[type].find((candidate) => candidate.key === field.visibleWhen?.key)
			?.defaultValue ??
		'') === field.visibleWhen.value;
