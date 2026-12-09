// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useSession } from '@/auth/auth-client';
import {
	RetainedFileDetails,
	RetainedFiles,
	UploadCleanupChoice,
	formatTotalUploadSize,
} from './UploadedDatabaseFiles';
import { describeCleanup, filesForDraftCleanup } from '@/lib/database-uploads';
import { useCallback, useMemo, useRef, useState } from 'react';
import { connectionsApi } from '@/api/connections';
import { ConfirmModal, ModalWithSteps, type StepperFooterAction } from '@/common/modal';
import { ConnectorLogo } from './ConnectorLogo';
import { ConnectionConnectStep } from '@/components/connectionsPage/steps/ConnectionConnectStep';
import { ConnectionSelectDataStep } from '@/components/connectionsPage/steps/ConnectionSelectDataStep';
import { ConnectionTypeStep } from '@/components/connectionsPage/steps/ConnectionTypeStep';
import {
	CONNECTION_EITHER_FIELDS,
	connectionFieldIsVisible,
	connectionFieldsFor,
	ConnectionType,
	type ConnectionFieldKey,
} from '@/enums/connection';
import type {
	Connection,
	ConnectionInput,
	ConnectionParams,
	RetainedUpload,
} from '@/types/connection';

const TYPE_STEP = 'Select Connector';
const CONNECT_STEP = 'Connect';
const SCHEMA_STEP = 'Select Schemas';

/**
 * Connectors whose backend honours a `schemas` ingestion allowlist and returns a
 * schema list from the connection test. Types absent here skip the picker step
 * and ingest everything the credentials can see.
 */
const SCHEMA_SELECTION_TYPES: ReadonlySet<ConnectionType> = new Set([
	ConnectionType.DATABRICKS,
	ConnectionType.SNOWFLAKE,
	ConnectionType.KYUUBI,
	ConnectionType.TRINO,
	ConnectionType.FABRIC,
	ConnectionType.ORACLE,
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

const toFieldValues = (params: ConnectionParams): FieldValues => {
	const stored = params as Record<string, unknown>;
	const normalized =
		params.type === ConnectionType.BIGQUERY
			? {
					...stored,
					project: stored.project ?? stored.database,
					datasets: stored.datasets ?? stored.schemas,
				}
			: stored;
	return Object.fromEntries(
		connectionFieldsFor(params.type)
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
	/**
	 * Editing when set. The connector type and database name are the connection's
	 * identity on the backend, so both are fixed for the life of the record.
	 */
	connection?: Connection | null;
	onConfirm: () => void;
	onCancel: () => void;
	onCleanup: (message: string) => void;
};

export const ConnectionModal = ({
	open,
	connection = null,
	onConfirm,
	onCancel,
	onCleanup,
}: ConnectionModalProps) => {
	const { data: session, isPending: loadingSession } = useSession();
	const userId = session?.user.id;
	const editing = connection != null;

	const [loading, setLoading] = useState(false);
	const [draftUploads, setDraftUploads] = useState<string[]>([]);
	const [confirmExit, setConfirmExit] = useState(false);
	const [removeUploads, setRemoveUploads] = useState(false);
	const [uploading, setUploading] = useState(false);
	const [cleaning, setCleaning] = useState(false);
	const [cleanupError, setCleanupError] = useState('');
	const [checkedFiles, setCheckedFiles] = useState<Set<string>>(() => new Set());
	const [pendingCleanup, setPendingCleanup] = useState<RetainedUpload[] | null>(null);
	const [cleanupNotice, setCleanupNotice] = useState('');
	const [fileSelection, setFileSelection] = useState({ path: '', revision: 0 });
	const [values, setValues] = useState<FieldValues>(() =>
		connection == null
			? defaultFieldValues(ConnectionType.POSTGRESQL)
			: toFieldValues(connection.connection),
	);
	const filesOnExit = filesForDraftCleanup(draftUploads, fileSelection.path, values.file_path);
	const queryClient = useQueryClient();
	const retainedKey = ['connections', 'retained-uploads', userId];
	const {
		data: retained = [],
		fetchStatus: retainedFetchStatus,
		isFetchedAfterMount: fetchedRetained,
		isError: listFailed,
		refetch,
	} = useQuery({
		queryKey: retainedKey,
		queryFn: connectionsApi.retainedUploads,
		enabled: open && !editing,
		staleTime: 0,
		refetchOnMount: 'always',
	});
	const refreshAfterCleanup = () => {
		if (editing) return;
		// A cleanup may have changed the server even if its response was lost.
		queryClient.setQueryData<RetainedUpload[]>(retainedKey, []);
		void refetch();
	};
	const rememberUpload = (path: string) => {
		setDraftUploads((paths) => (paths.includes(path) ? paths : [...paths, path]));
		const query = { queryKey: retainedKey, exact: true };
		void queryClient.cancelQueries(query).then(() => queryClient.invalidateQueries(query));
	};
	const requestCancel = useCallback(() => {
		if (loading) return;
		if (filesOnExit.length || uploading) {
			setRemoveUploads(false);
			setCleanupError('');
			setConfirmExit(true);
		} else onCancel();
	}, [filesOnExit.length, loading, onCancel, uploading]);

	const [testingConnection, setTestingConnection] = useState(false);
	const testRevision = useRef(0);
	const [isConnectionTested, setIsConnectionTested] = useState(false);
	const [testSuccessMessage, setTestSuccessMessage] = useState<string | null>(null);
	const [activeStep, setActiveStep] = useState(0);
	const [connectionType, setConnectionType] = useState<ConnectionType>(
		connection?.connection.type ?? ConnectionType.POSTGRESQL,
	);
	const [alert, setAlert] = useState<{ message: string; detail?: string } | null>(null);

	// The stored allowlist is what the picker reopens on, and what a re-test
	// falls back to rather than silently dropping the connection's scope.
	const initialSchemas = useMemo(
		() => (connection?.connection as { schemas?: string[] } | undefined)?.schemas ?? [],
		[connection],
	);

	// `availableSchemas` is populated from the connection-test response, so
	// there's no separate fetch.
	const [availableSchemas, setAvailableSchemas] = useState<string[]>([]);
	const [selectedSchemas, setSelectedSchemas] = useState<string[]>(initialSchemas);

	/**
	 * Credentials are stripped from everything the API hands back, so an edit
	 * form cannot show them. Blank therefore means "keep the stored one", which
	 * is how the backend reads it too.
	 */
	const keepCurrentKeys = useMemo<ReadonlySet<ConnectionFieldKey>>(() => {
		if (connection == null) return new Set();
		const stored = connection.connection as Record<string, unknown>;
		const bigQueryUsesAdc =
			connection.connection.type === ConnectionType.BIGQUERY &&
			(stored.auth_mode ?? 'service_account') === 'adc';
		return new Set(
			connectionFieldsFor(connection.connection.type)
				.filter(
					(field) =>
						field.secret === true &&
						stored[field.key] == null &&
						!(bigQueryUsesAdc && field.key === 'credentials_json'),
				)
				.map((field) => field.key),
		);
	}, [connection]);

	const readOnlyKeys = useMemo<ReadonlySet<ConnectionFieldKey>>(
		() => (editing ? new Set<ConnectionFieldKey>(['database']) : new Set()),
		[editing],
	);

	const supportsSchemaSelection = SCHEMA_SELECTION_TYPES.has(connectionType);

	// Naming a schema on the form replaces picking one from a list: the test has
	// already confirmed it exists, so there is nothing left to choose.
	const explicitSchema = (values.schema ?? '').trim();

	const steps = useMemo(() => {
		const base = editing ? ([CONNECT_STEP] as const) : ([TYPE_STEP, CONNECT_STEP] as const);
		return supportsSchemaSelection && !explicitSchema
			? ([...base, SCHEMA_STEP] as const)
			: base;
	}, [editing, supportsSchemaSelection, explicitSchema]);

	// `testOnly` fields (the Databricks schema filter) shape the connection test
	// but must not end up on the stored connection, so they are dropped unless
	// the payload is headed for the test endpoint.
	const buildConnection = useCallback(
		({ forTest = false }: { forTest?: boolean } = {}): ConnectionInput => {
			const fields = connectionFieldsFor(connectionType).filter(
				(field) => forTest || !field.testOnly,
			);
			const entries = fields.map((field) => [
				field.key,
				// Checkbox fields go over the wire as real booleans; the form
				// stores them as 'true'/'' like every other value.
				field.boolean
					? values[field.key] === 'true'
					: (values[field.key] ?? field.defaultValue ?? '').trim(),
			]);
			const base = { type: connectionType, ...Object.fromEntries(entries) };
			if (supportsSchemaSelection) {
				// A named schema is the allowlist; otherwise use whatever was picked.
				if (explicitSchema) {
					return { ...base, schemas: [explicitSchema] } as ConnectionInput;
				}
				if (selectedSchemas.length > 0) {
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
		[connectionType, values, supportsSchemaSelection, selectedSchemas, explicitSchema],
	);

	const fieldsComplete = useMemo(() => {
		const allRequiredPresent = connectionFieldsFor(connectionType).every(
			(field) =>
				!connectionFieldIsVisible(connectionType, field, values) ||
				field.optional ||
				keepCurrentKeys.has(field.key) ||
				(values[field.key] ?? field.defaultValue ?? '').trim().length > 0,
		);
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
		setCheckedFiles(new Set());
		setAlert(null);
		setActiveStep((prev) => Math.max(prev - 1, 0));
	}, []);

	const resetSchemaState = useCallback((): void => {
		setAvailableSchemas([]);
		setSelectedSchemas(initialSchemas);
	}, [initialSchemas]);

	const handleSelectType = (type: ConnectionType): void => {
		setCheckedFiles(new Set());
		setCleanupNotice('');
		testRevision.current++;
		setTestingConnection(false);
		setConnectionType(type);
		setValues(defaultFieldValues(type));
		setAlert(null);
		setIsConnectionTested(false);
		setTestSuccessMessage(null);
		resetSchemaState();
		setActiveStep(1);
	};

	const reuseFile = (file: RetainedUpload) => {
		if (onTypeStep || connectionType !== file.kind) {
			handleSelectType(file.kind);
			setValues({ file_path: file.file_path });
		} else {
			handleFieldChange('file_path', file.file_path);
			setCheckedFiles(new Set());
			setCleanupNotice('');
		}
		setFileSelection((value) => ({ path: file.file_path, revision: value.revision + 1 }));
	};

	const handleFieldChange = (key: ConnectionFieldKey, value: string): void => {
		testRevision.current++;
		setTestingConnection(false);
		setValues((prev) => ({ ...prev, [key]: value }));
		setIsConnectionTested(false);
		setTestSuccessMessage(null);
		setAlert(null);
		// Credentials changed — any previously fetched schemas are now stale.
		resetSchemaState();
	};

	const finishCancel = async () => {
		if (removeUploads) {
			setCleaning(true);
			try {
				const res = await connectionsApi.cleanupUploads(filesOnExit);
				if (res.error || res.failed.length > 0) refreshAfterCleanup();
				if (res.error) {
					setCleanupError(
						res.message ?? 'Could not clean up uploaded files. Please retry.',
					);
					return;
				}
				const message = describeCleanup(res);
				if (res.failed.length) {
					const outstanding = new Set(res.failed);
					setDraftUploads(res.failed);
					if (
						values.file_path &&
						[...res.removed, ...res.already_missing].includes(values.file_path)
					)
						handleFieldChange('file_path', '');
					if (fileSelection.path && !outstanding.has(fileSelection.path))
						setFileSelection((previous) => ({
							path: '',
							revision: previous.revision + 1,
						}));
					setCleanupError(message);
					return;
				}
				onCleanup(message);
			} catch {
				refreshAfterCleanup();
				setCleanupError('Could not clean up uploaded files. Please retry.');
				return;
			} finally {
				setCleaning(false);
			}
		}
		onCancel();
	};

	const deleteSelected = async () => {
		if (!pendingCleanup || cleaning) return;
		const paths = pendingCleanup.map((file) => file.file_path);
		setCleaning(true);
		setCleanupError('');
		try {
			const result = await connectionsApi.cleanupUploads(paths);
			refreshAfterCleanup();
			if (result.error) {
				setCleanupError(
					result.message || 'Could not clean up uploaded files. Please retry.',
				);
				return;
			}
			const cleared = new Set([...result.removed, ...result.already_missing]);
			setDraftUploads((draft) => draft.filter((path) => !cleared.has(path)));
			if (values.file_path && cleared.has(values.file_path))
				handleFieldChange('file_path', '');
			const message = describeCleanup(result);
			if (result.failed.length) {
				setPendingCleanup(
					pendingCleanup.filter((file) => result.failed.includes(file.file_path)),
				);
				setCheckedFiles(new Set(result.failed));
				setCleanupError(message);
				return;
			}
			setCleanupNotice(message);
			setCheckedFiles(new Set());
			setPendingCleanup(null);
		} catch {
			setCleanupError('Could not clean up uploaded files. Please retry.');
			refreshAfterCleanup();
		} finally {
			setCleaning(false);
		}
	};

	const handleTestConnection = useCallback(async (): Promise<void> => {
		const revision = ++testRevision.current;
		setTestingConnection(true);
		setAlert(null);
		setTestSuccessMessage(null);

		const res = await connectionsApi.test(
			buildConnection({ forTest: true }),
			connection?.database_name,
		);
		if (revision !== testRevision.current) return;
		setTestingConnection(false);

		if ('error' in res && res.error) {
			setIsConnectionTested(false);
			setAlert({ message: 'Connection test failed.', detail: res.message });
			return;
		}

		if (!('success' in res) || !res.success) {
			setIsConnectionTested(false);
			setAlert({ message: 'Connection test failed.' });
			return;
		}

		setIsConnectionTested(true);
		setTestSuccessMessage('Connection successful.');
		// The test response carries the connection's schemas — feed the picker.
		setAvailableSchemas(res.schemas);
		setAlert(null);
	}, [buildConnection, connection]);

	const handleSubmit = useCallback(async (): Promise<void> => {
		if (!isConnectionTested) {
			setAlert({
				message: editing
					? 'Test the connection before saving.'
					: 'Test the connection before creating it.',
			});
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
			setAlert({
				message: editing ? 'Failed to update connection.' : 'Failed to create connection.',
				detail: res.message,
			});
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
						key={fileSelection.revision}
						onUploaded={rememberUpload}
						onUploadingChange={setUploading}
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
			case SCHEMA_STEP:
				return (
					<div className="flex flex-col gap-2">
						<p className="px-2 text-xs text-secondary">
							{connectionType === ConnectionType.ORACLE
								? 'Leave empty to ingest only the connecting user’s own schema.'
								: 'Leave empty to ingest all schemas.'}
						</p>
						<ConnectionSelectDataStep
							availableDatabases={availableSchemas}
							selectedDatabases={selectedSchemas}
							onSelectionChange={setSelectedSchemas}
						/>
					</div>
				);
			default:
				return null;
		}
	};

	const footerActions: StepperFooterAction[] = useMemo(() => {
		if (onTypeStep) {
			return [{ label: 'Cancel', onClick: requestCancel, variant: 'outline' }];
		}

		const actions: StepperFooterAction[] = [
			activeStep === 0
				? { label: 'Cancel', onClick: requestCancel, variant: 'outline' }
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
		requestCancel,
		onTypeStep,
		steps.length,
		testingConnection,
	]);

	return (
		<>
			<ModalWithSteps
				dismissible
				contentClassName="h-[min(70vh,520px)]"
				inert={confirmExit || pendingCleanup !== null}
				open={open}
				onClose={requestCancel}
				titleIcon={
					onTypeStep ? undefined : <ConnectorLogo type={connectionType} size={24} />
				}
				title={editing ? `Edit ${connection.database_name}` : 'Create New Connection'}
				steps={steps}
				activeStep={activeStep}
				onActiveStepChange={(step) => {
					setCheckedFiles(new Set());
					setActiveStep(step);
				}}
				footerActions={footerActions}
				alert={alert && [alert.message, alert.detail].filter(Boolean).join(' ')}
			>
				{cleanupNotice && (
					<p
						role="status"
						className="mx-2 mb-2 break-words text-sm text-body dark:text-zinc-300"
					>
						{cleanupNotice}
					</p>
				)}
				{!editing &&
					!loading &&
					(!loadingSession || userId) &&
					(onTypeStep ||
						connectionType === ConnectionType.DUCKDB ||
						connectionType === ConnectionType.SQLITE) &&
					(listFailed ? (
						<p role="alert" className="mx-2 text-sm">
							{'Could not load retained database files.'}{' '}
							<button
								type="button"
								className="text-[#76b900] underline"
								onClick={() => void refetch()}
							>
								Retry
							</button>
						</p>
					) : !fetchedRetained || (!retained.length && retainedFetchStatus !== 'idle') ? (
						<p
							role="status"
							className="mx-2 mb-2 text-sm text-secondary dark:text-zinc-400"
						>
							Loading retained database files…
						</p>
					) : (
						<RetainedFiles
							key={`${userId ?? ''}:${onTypeStep ? TYPE_STEP : connectionType}`}
							userId={userId}
							showTypeFilter={onTypeStep}
							checked={checkedFiles}
							onCheckedChange={(paths) => {
								setCleanupNotice('');
								setCheckedFiles(paths);
							}}
							onCleanup={(files) => {
								setCleanupError('');
								setPendingCleanup(files);
							}}
							files={retained.filter(
								(file) =>
									onTypeStep ||
									(file.kind === connectionType &&
										file.file_path !== values.file_path),
							)}
							onSelect={reuseFile}
						/>
					))}
				{renderStepContent(activeStep)}
			</ModalWithSteps>
			{confirmExit && (
				<ConfirmModal
					dismissible
					open={open}
					title={editing ? 'Discard connection changes?' : 'Cancel new connection?'}
					message={
						<UploadCleanupChoice
							paths={filesOnExit}
							remove={removeUploads}
							onChange={setRemoveUploads}
							disabled={cleaning}
						/>
					}
					cancelLabel="Continue configuring"
					confirmLabel={removeUploads ? 'Delete files and exit' : 'Keep files and exit'}
					onCancel={() => {
						if (!cleaning) setConfirmExit(false);
					}}
					onConfirm={finishCancel}
					confirmDisabled={removeUploads && uploading}
					confirming={cleaning}
					tone={removeUploads ? 'danger' : 'default'}
					error={cleanupError || null}
				/>
			)}
			{pendingCleanup && (
				<ConfirmModal
					dismissible
					open={open}
					title="Delete the selected database files?"
					message={
						<>
							<p className="mb-1 font-medium">
								{`Files selected: ${pendingCleanup.length.toLocaleString()} · Total size: ${formatTotalUploadSize(pendingCleanup)}`}
							</p>
							<p>
								Deleting these shared copies also removes them from other open
								drafts.
							</p>
							<ul className="mt-2 max-h-48 list-disc space-y-1 overflow-y-auto pl-5">
								{pendingCleanup.map((file) => (
									<li key={file.file_path}>
										<RetainedFileDetails file={file} showVersion />
									</li>
								))}
							</ul>
						</>
					}
					confirmLabel={cleanupError ? 'Retry cleanup' : 'Confirm deletion'}
					onCancel={() => {
						if (!cleaning) setPendingCleanup(null);
					}}
					onConfirm={deleteSelected}
					confirming={cleaning}
					error={cleanupError || null}
				/>
			)}
		</>
	);
};
