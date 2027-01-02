// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useMemo, useRef, useState } from 'react';
import { connectionsApi } from '@/api/connections';
import { ModalWithSteps, type StepperFooterAction } from '@/common/modal';
import { ConnectionConnectStep } from '@/components/connectionsPage/steps/ConnectionConnectStep';
import {
	normalizeConnectionType,
	preservesFieldWhitespace,
	resolvePickerNames,
} from './steps/selectableDatabases';
import { ConnectionSelectDataStep } from '@/components/connectionsPage/steps/ConnectionSelectDataStep';
import { ConnectionTypeStep } from '@/components/connectionsPage/steps/ConnectionTypeStep';
import {
	CONNECTION_EITHER_FIELDS,
	connectionFieldIsVisible,
	connectionFieldsFor,
	ConnectionType,
	type ConnectionFieldKey,
} from '@/enums/connection';
import type { Connection, ConnectionInput, ConnectionParams } from '@/types/connection';
import { effectiveSetting } from './effectiveSetting';

const TYPE_STEP = 'Select Connector';
const CONNECT_STEP = 'Connect';
const SCHEMA_STEP = 'Select Schemas';

/**
 * Connectors whose backend honours a `schemas` ingestion allowlist and returns a
 * schema list from the connection test. Types absent here skip the picker step
 * and ingest everything the credentials can see.
 */
const SCHEMA_SELECTION_TYPES: ReadonlySet<ConnectionType> = new Set([
	ConnectionType.MSSQL,
	ConnectionType.DATABRICKS,
	ConnectionType.POSTGRESQL,
	ConnectionType.REDSHIFT,
	ConnectionType.SNOWFLAKE,
	ConnectionType.KYUUBI,
	ConnectionType.TRINO,
	ConnectionType.PRESTO,
	ConnectionType.FABRIC,
	ConnectionType.ORACLE,
	ConnectionType.ATHENA,
	ConnectionType.ODBC,
]);

type FieldValues = Partial<Record<ConnectionFieldKey, string>>;

const defaultFieldValues = (type: ConnectionType): FieldValues =>
	Object.fromEntries(
		connectionFieldsFor(type)
			.filter((field) => field.defaultValue != null)
			.map((field) => [field.key, field.defaultValue]),
	);

/** The form stores every value as a string; a checkbox is 'true'/''. */
const toFieldValue = (raw: unknown): string => {
	if (typeof raw === 'boolean') return raw ? 'true' : '';
	if (typeof raw === 'number' && Number.isFinite(raw)) return String(raw);
	if (Array.isArray(raw)) {
		return raw.filter((value): value is string => typeof value === 'string').join('\n');
	}
	return typeof raw === 'string' ? raw : '';
};

/**
 * A checkbox's stored value as 'true'/''. A connection saved through the API
 * can hold a flag as a string ('1', 'yes', 'TRUE'), which the backend reads as
 * on; reading only `true` here would untick it and turn it off on save.
 */
const toBooleanFieldValue = (raw: unknown): string =>
	raw === true || ['1', 'true', 'yes'].includes(String(raw).trim().toLowerCase()) ? 'true' : '';

/**
 * Settings an edit can change while a blank credential still means "keep the
 * stored one": the connection's identity and what it ingests. Any other setting
 * may change who receives the credential, so the backend refuses a blank one
 * once it differs (see `_NOT_DESTINATION` in the connections service).
 */
const KEEPS_STORED_CREDENTIAL: ReadonlySet<string> = new Set([
	'database',
	'schema',
	'schemas',
	'datasets',
	'project',
	'location',
	'sso_federation',
	'table_allow_regex',
	'table_deny_regex',
]);

const toFieldValues = (params: ConnectionParams): FieldValues => {
	const stored = params as Record<string, unknown>;
	const type = normalizeConnectionType(params.type);
	const normalized =
		type === ConnectionType.BIGQUERY
			? {
					...stored,
					project: stored.project ?? stored.database,
					datasets: stored.datasets ?? stored.schemas,
				}
			: stored;
	return Object.fromEntries(
		connectionFieldsFor(type)
			.filter((field) => normalized[field.key] != null || field.defaultValue != null)
			.map((field) => [
				field.key,
				normalized[field.key] == null
					? (field.defaultValue ?? '')
					: field.boolean
						? toBooleanFieldValue(normalized[field.key])
						: toFieldValue(normalized[field.key]),
			]),
	);
};

export type ConnectionModalProps = {
	open: boolean;
	/** The connector type and database name are fixed when editing. */
	connection?: Connection | null;
	onConfirm: () => void;
	onCancel: () => void;
};

export const ConnectionModal = ({
	open,
	connection = null,
	onConfirm,
	onCancel,
}: ConnectionModalProps) => {
	const editing = connection != null;

	const [loading, setLoading] = useState(false);
	const [testingConnection, setTestingConnection] = useState(false);
	const testRevisionRef = useRef(0);
	const [isConnectionTested, setIsConnectionTested] = useState(false);
	const [testSuccessMessage, setTestSuccessMessage] = useState<string | null>(null);
	const [activeStep, setActiveStep] = useState(0);
	const [connectionType, setConnectionType] = useState<ConnectionType>(() =>
		connection == null
			? ConnectionType.POSTGRESQL
			: normalizeConnectionType(connection.connection.type),
	);
	const [values, setValues] = useState<FieldValues>(() =>
		connection == null
			? defaultFieldValues(ConnectionType.POSTGRESQL)
			: toFieldValues(connection.connection),
	);
	const [alert, setAlert] = useState<string | null>(null);

	// The stored allowlist is what the picker reopens on, and what a re-test
	// falls back to rather than silently dropping the connection's scope.
	const initialSchemas = useMemo(
		() => (connection?.connection as { schemas?: string[] } | undefined)?.schemas ?? [],
		[connection],
	);

	// `availableSchemas` is populated from the connection-test response, so
	// there's no separate fetch.
	const [schemaMatches, setSchemaMatches] = useState<Record<string, string[]>>({});
	const [availableSchemas, setAvailableSchemas] = useState<string[]>([]);
	const [selectedSchemas, setSelectedSchemas] = useState<string[]>(initialSchemas);

	/**
	 * Credentials are stripped from everything the API hands back, so an edit
	 * form cannot show them. Blank therefore means "keep the stored one", which
	 * is how the backend reads it too, until a server setting or the user
	 * changes: then the backend refuses a blank credential and it has to be
	 * entered again.
	 */
	const keepCurrentKeys = useMemo<ReadonlySet<ConnectionFieldKey>>(() => {
		if (connection == null) return new Set();
		const storedType = normalizeConnectionType(connection.connection.type);
		const initial = toFieldValues(connection.connection);
		const serverSettingsChanged = connectionFieldsFor(storedType).some(
			(field) =>
				field.secret !== true &&
				!KEEPS_STORED_CREDENTIAL.has(field.key) &&
				effectiveSetting(storedType, field.key, values[field.key], values.host) !==
					effectiveSetting(storedType, field.key, initial[field.key], initial.host),
		);
		if (serverSettingsChanged) return new Set();
		const stored = connection.connection as Record<string, unknown>;
		const bigQueryUsesAdc =
			storedType === ConnectionType.BIGQUERY &&
			(stored.auth_mode ?? 'service_account') === 'adc';
		return new Set(
			connectionFieldsFor(storedType)
				.filter(
					(field) =>
						field.secret === true &&
						stored[field.key] == null &&
						!(bigQueryUsesAdc && field.key === 'credentials_json'),
				)
				.map((field) => field.key),
		);
	}, [connection, values]);

	const readOnlyKeys = useMemo<ReadonlySet<ConnectionFieldKey>>(
		() => (editing ? new Set<ConnectionFieldKey>(['database']) : new Set()),
		[editing],
	);

	const supportsSchemaSelection = SCHEMA_SELECTION_TYPES.has(connectionType);

	// Naming a schema on the form replaces picking one from a list: the test has
	// already confirmed it exists, so there is nothing left to choose.
	const explicitSchema = (values.schema ?? '').trim();

	const steps = useMemo(() => {
		const base = editing ? [CONNECT_STEP] : [TYPE_STEP, CONNECT_STEP];
		return supportsSchemaSelection && !explicitSchema ? [...base, SCHEMA_STEP] : base;
	}, [editing, supportsSchemaSelection, explicitSchema]);

	// `testOnly` fields (the Databricks schema filter) shape the connection test
	// but must not end up on the stored connection, so they are dropped unless
	// the payload is headed for the test endpoint.
	const buildConnection = useCallback(
		({ forTest = false }: { forTest?: boolean } = {}): ConnectionInput => {
			const fields = connectionFieldsFor(connectionType).filter(
				(field) => forTest || !field.testOnly,
			);
			const entries = fields.map((field) => {
				const raw = values[field.key] ?? field.defaultValue ?? '';
				return [
					field.key,
					// Checkbox fields go over the wire as real booleans; the form
					// stores them as 'true'/'' like every other value.
					field.boolean
						? values[field.key] === 'true'
						: preservesFieldWhitespace(connectionType, field.key)
							? raw
							: raw.trim(),
				];
			});
			const base = { type: connectionType, ...Object.fromEntries(entries) };
			if (supportsSchemaSelection) {
				// A named schema is the allowlist; otherwise use whatever was picked.
				if (explicitSchema) {
					return { ...base, schemas: [explicitSchema] } as ConnectionInput;
				}
				// Retesting after a toggle still needs matches for the saved
				// spellings. Only the actual selection is sent on save.
				if (forTest && editing && connectionType === ConnectionType.MSSQL) {
					return {
						...base,
						schemas: [...new Set([...initialSchemas, ...selectedSchemas])],
					} as ConnectionInput;
				}
				// On SQL Server edits omission preserves the previous list. An
				// explicit empty array clears it when the last box is unchecked.
				if (
					selectedSchemas.length > 0 ||
					(editing &&
						connectionType === ConnectionType.MSSQL &&
						initialSchemas.length > 0)
				) {
					return { ...base, schemas: selectedSchemas } as ConnectionInput;
				}
			}
			if (connectionType === ConnectionType.BIGQUERY) {
				const datasets = (values.datasets ?? '')
					.split(/[\n,]/)
					.map((dataset) => dataset.trim())
					.filter(Boolean);
				return { ...base, datasets } as ConnectionInput;
			}
			return base as ConnectionInput;
		},
		[
			connectionType,
			values,
			supportsSchemaSelection,
			selectedSchemas,
			explicitSchema,
			editing,
			initialSchemas,
		],
	);

	const fieldsComplete = useMemo(() => {
		const allRequiredPresent = connectionFieldsFor(connectionType).every((field) => {
			if (
				!connectionFieldIsVisible(connectionType, field, values) ||
				field.optional ||
				keepCurrentKeys.has(field.key)
			) {
				return true;
			}
			const raw = values[field.key] ?? field.defaultValue ?? '';
			return preservesFieldWhitespace(connectionType, field.key)
				? raw.length > 0
				: raw.trim().length > 0;
		});
		// Alternative credentials are each optional on their own, so the "every
		// required field" check above cannot see that one of them is still needed.
		const alternatives = CONNECTION_EITHER_FIELDS[connectionType];
		const alternativeSatisfied =
			alternatives == null ||
			alternatives.some(
				(key) => keepCurrentKeys.has(key) || (values[key] ?? '').trim().length > 0,
			);

		return allRequiredPresent && alternativeSatisfied;
	}, [connectionType, values, keepCurrentKeys]);

	const onTypeStep = steps[activeStep] === TYPE_STEP;
	const canContinue = onTypeStep ? false : fieldsComplete;

	const handleNext = useCallback((): void => {
		setAlert(null);
		setActiveStep((prev) => Math.min(prev + 1, steps.length - 1));
	}, [steps.length]);

	const handleBack = useCallback((): void => {
		setAlert(null);
		setActiveStep((prev) => Math.max(prev - 1, 0));
	}, []);

	const resetSchemaState = useCallback((): void => {
		setAvailableSchemas([]);
		setSchemaMatches({});
		setSelectedSchemas(initialSchemas);
	}, [initialSchemas]);

	const handleSchemaSelectionChange = useCallback((schemas: string[]): void => {
		setSelectedSchemas(schemas);
		setAlert(null);
	}, []);

	const handleSelectType = (type: ConnectionType): void => {
		testRevisionRef.current += 1;
		setConnectionType(type);
		setValues(defaultFieldValues(type));
		setAlert(null);
		setIsConnectionTested(false);
		setTestSuccessMessage(null);
		resetSchemaState();
		setActiveStep(1);
	};

	const handleFieldChange = (key: ConnectionFieldKey, value: string): void => {
		testRevisionRef.current += 1;
		setValues((prev) => ({ ...prev, [key]: value }));
		setIsConnectionTested(false);
		setTestSuccessMessage(null);
		setAlert(null);
		// Credentials changed — any previously fetched schemas are now stale.
		resetSchemaState();
	};

	const handleTestConnection = useCallback(async (): Promise<void> => {
		const testRevision = testRevisionRef.current;
		setTestingConnection(true);
		setAlert(null);
		setTestSuccessMessage(null);

		const res = await connectionsApi.test(
			buildConnection({ forTest: true }),
			connection?.database_name,
		);
		setTestingConnection(false);
		if (testRevision !== testRevisionRef.current) return;

		if ('error' in res && res.error) {
			setIsConnectionTested(false);
			setAlert(res.message ?? 'Connection test failed.');
			return;
		}

		if (!('success' in res)) {
			setIsConnectionTested(false);
			setAlert('Connection test failed.');
			return;
		}

		setIsConnectionTested(true);
		setTestSuccessMessage('Connection successful.');
		// The test response carries the connection's schemas — feed the picker.
		setAvailableSchemas(res.schemas);
		setSchemaMatches(res.schema_matches ?? {});
		setAlert(null);
	}, [buildConnection, connection]);

	const handleSubmit = useCallback(async (): Promise<void> => {
		if (!isConnectionTested) {
			setAlert(`Connection must be tested before ${editing ? 'saving' : 'creating'}.`);
			return;
		}

		setLoading(true);
		setAlert(null);
		const input = buildConnection();
		const res =
			connection == null
				? await connectionsApi.create(input)
				: await connectionsApi.update(connection.database_name, input);
		setLoading(false);

		if ('error' in res && res.error) {
			setAlert(res.message ?? `Failed to ${editing ? 'update' : 'create'} the connection.`);
			return;
		}

		onConfirm();
	}, [buildConnection, connection, editing, isConnectionTested, onConfirm]);

	const renderStepContent = (step: number) => {
		switch (steps[step]) {
			case TYPE_STEP:
				return <ConnectionTypeStep onSelect={handleSelectType} />;
			case CONNECT_STEP:
				return (
					<ConnectionConnectStep
						connectionType={connectionType}
						values={values}
						onFieldChange={handleFieldChange}
						readOnlyKeys={readOnlyKeys}
						keepCurrentKeys={keepCurrentKeys}
						testSuccessMessage={testSuccessMessage}
						onTestConnection={() => {
							void handleTestConnection();
						}}
						testDisabled={!fieldsComplete || loading}
						testingConnection={testingConnection}
					/>
				);
			case SCHEMA_STEP: {
				const isSqlServer = connectionType === ConnectionType.MSSQL;
				return (
					<div className="flex flex-col gap-2">
						<p className="px-2 text-xs text-secondary">
							{connectionType === ConnectionType.ORACLE
								? 'Leave empty to ingest only the connecting user’s own schema.'
								: 'Leave empty to ingest all schemas.'}
						</p>
						<ConnectionSelectDataStep
							availableDatabases={availableSchemas}
							selectedDatabases={
								isSqlServer
									? resolvePickerNames(selectedSchemas, schemaMatches)
									: selectedSchemas
							}
							savedDatabases={
								isSqlServer
									? resolvePickerNames(initialSchemas, schemaMatches)
									: undefined
							}
							showUnavailable={isSqlServer}
							onSelectionChange={handleSchemaSelectionChange}
						/>
					</div>
				);
			}
			default:
				return null;
		}
	};

	const footerActions: StepperFooterAction[] = useMemo(() => {
		if (onTypeStep) {
			return [{ label: 'Cancel', onClick: onCancel, variant: 'outline' }];
		}

		const actions: StepperFooterAction[] = [
			activeStep === 0
				? { label: 'Cancel', onClick: onCancel, variant: 'outline' }
				: { label: 'Back', onClick: handleBack, variant: 'outline' },
		];

		const isLastStep = activeStep === steps.length - 1;
		// Require a successful test before advancing so the schema list can load.
		const blocked = !canContinue || loading || testingConnection || !isConnectionTested;

		actions.push(
			isLastStep
				? {
						label: editing ? 'Save' : 'Create',
						onClick: () => {
							void handleSubmit();
						},
						disabled: blocked,
						loading,
					}
				: { label: 'Next', onClick: handleNext, disabled: blocked, loading },
		);

		return actions;
	}, [
		activeStep,
		canContinue,
		editing,
		handleBack,
		handleNext,
		handleSubmit,
		isConnectionTested,
		loading,
		onCancel,
		onTypeStep,
		steps.length,
		testingConnection,
	]);

	return (
		<ModalWithSteps
			open={open}
			onClose={onCancel}
			title={editing ? `Edit ${connection.database_name}` : 'Create New Connection'}
			steps={steps}
			activeStep={activeStep}
			onActiveStepChange={setActiveStep}
			footerActions={footerActions}
			alert={alert}
		>
			{renderStepContent(activeStep)}
		</ModalWithSteps>
	);
};
