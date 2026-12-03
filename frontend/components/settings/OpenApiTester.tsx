// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { useQuery } from '@tanstack/react-query';
import { requests } from '@/api/requests';
import { Button, CopyButton } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { useLocale } from './guide-locale';
import { ButtonTheme, Size } from '@/enums/button';
import type { Message } from './guide-locale';
import {
	openApiDescription,
	openApiParameterDescription,
	openApiRequestBodyDescription,
} from '@/lib/openapi-localization';
import type { OpenApiDocument, PublishedOpenApiOperation } from '@/types/openapi';
import {
	fieldsSchema,
	outcomeSchema,
	useDebugEntry,
	markCleared,
	readClearVersion,
	useClearVersion,
} from './mcp-debug-storage';
import { CodePreview, formatJson, languages } from './CodePreview';
import { openApiSpec } from './integration-guides';

const field =
	'w-full min-w-0 rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-heading focus:border-brand focus:ring-2 focus:ring-brand/25 focus:outline-none dark:border-zinc-600 dark:bg-zinc-950 dark:text-zinc-100';
const queryOptions = {
	queryKey: ['agent-resources', 'openapi'],
	queryFn: async ({ signal }: { signal: AbortSignal }) => {
		const spec = await requests.getPublicResource<OpenApiDocument>(openApiSpec, signal);
		const operations = Object.entries(spec.paths).flatMap(([path, item]) =>
			Object.entries(item).flatMap(([method, operation]) =>
				operation?.operationId
					? [{ id: operation.operationId, path, method, operation }]
					: [],
			),
		);
		return { operations, schemas: spec.components?.schemas ?? {} };
	},
	staleTime: Infinity,
	retry: false,
};

const httpErrors: Partial<Record<number, Message>> = {
	400: 'Check the request parameters or body.',
	401: 'Sign in again to run this request.',
	403: 'You do not have permission to run this request.',
	404: 'The requested resource was not found.',
	405: 'This HTTP method is unavailable for the endpoint.',
	408: 'The API request timed out.',
	409: 'The request conflicts with the current resource state.',
	422: 'Check the request parameters or body.',
	429: 'Too many requests. Try again later.',
	500: 'The API server could not complete the request.',
	502: 'The API service is temporarily unavailable.',
	503: 'The API service is temporarily unavailable.',
	504: 'The API request timed out.',
};

type OperationProps = {
	storagePrefix: string;
	id: string;
	path: string;
	method: string;
	operation: PublishedOpenApiOperation;
};
const OperationRequest = (props: OperationProps) => {
	const scope = props.storagePrefix + ':' + props.id;
	const version = useClearVersion(scope);
	return <OperationForm key={version} {...props} />;
};
const OperationForm = ({ storagePrefix, id, path, method, operation }: OperationProps) => {
	const { locale, t } = useLocale();
	const pending = useRef<AbortController | null>(null);
	const [formatError, setFormatError] = useState(false);
	const [previewLanguage, setPreviewLanguage] = useState('auto');
	const [running, setRunning] = useState(false);
	const scope = storagePrefix + ':' + id;
	const accountVersion = readClearVersion(storagePrefix);
	const opVersion = readClearVersion(scope);
	const current = () =>
		accountVersion === readClearVersion(storagePrefix) && opVersion === readClearVersion(scope);
	const [clearFailed, setClearFailed] = useState(false);
	const [fields, saveFields, fieldsFailed, clearFields] = useDebugEntry(
		storagePrefix + ':fields:' + id,
		fieldsSchema,
		{},
		current,
	);
	const [{ result, error }, saveOutcome, outcomeFailed, clearOutcome] = useDebugEntry(
		storagePrefix + ':outcome:' + id,
		outcomeSchema,
		{},
		current,
	);
	const responsePreview = useMemo(() => {
		const raw = result?.body ?? '';
		if (previewLanguage === 'auto' || previewLanguage === 'json') {
			try {
				return { text: formatJson(raw), language: 'json' };
			} catch {
				return { text: raw, language: previewLanguage };
			}
		}
		return { text: raw, language: previewLanguage };
	}, [result?.body, previewLanguage]);
	useEffect(() => () => pending.current?.abort(), []);

	const allowedPost = ['/api/question-entity-coverage', '/api/chat/completions'].includes(path);
	const runnable =
		path.startsWith('/api/') && (method === 'get' || (method === 'post' && allowedPost));
	const parameters = (operation.parameters ?? [])
		.filter(({ in: location }) => ['query', 'path'].includes(location))
		.map((parameter) => ({
			...parameter,
			field: `${parameter.in}:${parameter.name}`,
			required: parameter.required || parameter.in === 'path',
			help:
				openApiParameterDescription(locale, id, parameter.in, parameter.name) ??
				parameter.description,
		}));
	const bodyHelp = openApiRequestBodyDescription(locale, id);
	if (!runnable) {
		return <p className="text-sm">{t('This operation is available as documentation only.')}</p>;
	}

	const run = async (event: FormEvent<HTMLFormElement>) => {
		event.preventDefault();
		if (pending.current) return;

		const form = event.currentTarget;
		const values = new FormData(form);
		const invalid = (
			message: NonNullable<typeof error>['message'],
			field: string,
			parameter?: string,
		) => {
			saveOutcome({ error: { message, field, parameter } });
			const input = form.elements.namedItem(field);
			if (input instanceof HTMLElement) input.focus();
		};
		const query = new URLSearchParams();
		let route = path;
		for (const parameter of parameters) {
			const value = String(values.get(parameter.field) ?? '');
			if (parameter.required && !value.trim()) {
				invalid('Enter a value for {name}.', parameter.field, parameter.name);
				return;
			}
			if (parameter.in === 'path') {
				if (value === '.' || value === '..') {
					invalid('Enter a valid path parameter.', parameter.field);
					return;
				}
				route = route.replace('{' + parameter.name + '}', encodeURIComponent(value));
			} else if (value) {
				query.set(parameter.name, value);
			}
		}
		const body = String(values.get('json') ?? '').trim();
		if (!body && operation.requestBody?.required) {
			invalid('Enter a JSON request body.', 'json');
			return;
		}
		if (body) {
			try {
				JSON.parse(body);
			} catch {
				invalid('Enter a valid JSON request body.', 'json');
				return;
			}
		}

		const controller = new AbortController();
		pending.current = controller;
		setRunning(true);
		try {
			const response = await requests.inspect(
				route.slice('/api'.length) + (query.size ? '?' + query : ''),
				method === 'get' ? 'get' : 'post',
				body || undefined,
				controller.signal,
			);
			if (!controller.signal.aborted) {
				saveOutcome({
					result: {
						status: response.status,
						body: response.data ?? '',
					},
				});
			}
		} catch {
			if (!controller.signal.aborted)
				saveOutcome({ error: { message: 'Unable to send the API request.' } });
		} finally {
			if (pending.current === controller) pending.current = null;
			if (!controller.signal.aborted) setRunning(false);
		}
	};

	return (
		<>
			<form onSubmit={run} noValidate className="space-y-4">
				{parameters.length > 0 && (
					<fieldset className="min-w-0">
						<legend className="mb-2 text-sm font-semibold text-heading dark:text-zinc-100">
							{t('Request parameters')}
						</legend>
						<div className="grid gap-3 @lg:grid-cols-2">
							{parameters.map((parameter) => (
								<label key={parameter.field} className="min-w-0 space-y-1.5">
									<span className="flex flex-wrap items-baseline gap-x-2 text-sm">
										<code className="font-medium wrap-anywhere">
											{parameter.name}
										</code>
										{parameter.required && (
											<span className="text-xs">
												{t('Required parameter')}
											</span>
										)}
									</span>
									<input
										name={parameter.field}
										value={fields[parameter.field] ?? ''}
										onChange={(e) =>
											saveFields({
												...fields,
												[parameter.field]: e.target.value,
											})
										}
										required={parameter.required}
										aria-invalid={error?.field === parameter.field || undefined}
										aria-describedby={
											error?.field === parameter.field
												? `validation-${id}`
												: undefined
										}
										className={field + ' font-mono'}
									/>
									{parameter.help && (
										<span className="block text-xs leading-relaxed wrap-anywhere">
											{parameter.help}
										</span>
									)}
								</label>
							))}
						</div>
					</fieldset>
				)}
				{operation.requestBody && (
					<div className="space-y-1.5 text-sm font-medium">
						<div className="flex flex-wrap items-center justify-between gap-2">
							<label htmlFor={`json-${id}`}>{t('JSON request body')}</label>
							<Button
								type="button"
								theme={ButtonTheme.Minimal}
								size={Size.SMALL}
								disabled={!fields.json?.trim()}
								onClick={() => {
									try {
										saveFields({ ...fields, json: formatJson(fields.json) });
										setFormatError(false);
									} catch {
										setFormatError(true);
									}
								}}
							>
								{t('Format JSON')}
							</Button>
						</div>
						<textarea
							id={`json-${id}`}
							name="json"
							value={fields.json ?? ''}
							onChange={(e) => {
								setFormatError(false);
								saveFields({ ...fields, json: e.target.value });
							}}
							required={operation.requestBody.required}
							aria-invalid={formatError || error?.field === 'json' || undefined}
							aria-describedby={
								formatError
									? `format-error-${id}`
									: error?.field === 'json'
										? `validation-${id}`
										: undefined
							}
							rows={5}
							spellCheck={false}
							className={field + ' block resize-y font-mono'}
							placeholder="{}"
						/>
						{formatError && (
							<p
								id={`format-error-${id}`}
								role="alert"
								className="text-red-700 dark:text-red-400"
							>
								{t('Enter a valid JSON request body.')}
							</p>
						)}
						{bodyHelp && (
							<span className="block text-xs font-normal leading-relaxed">
								{bodyHelp}
							</span>
						)}
					</div>
				)}
				<div className="flex flex-wrap items-center gap-2">
					<Button type="submit" loading={running}>
						{t(running ? 'Sending request…' : 'Run request')}
					</Button>
					<Button
						type="button"
						theme={ButtonTheme.Secondary}
						onClick={() => {
							pending.current?.abort();
							pending.current = null;
							setRunning(false);
							setFormatError(false);
							const fieldsCleared = clearFields();
							const outcomeCleared = clearOutcome();
							if (!fieldsCleared || !outcomeCleared) return;
							try {
								markCleared(scope);
							} catch {
								setClearFailed(true);
							}
						}}
					>
						{t('Clear this operation')}
					</Button>
				</div>
			</form>
			{(clearFailed || fieldsFailed || outcomeFailed) && (
				<p role="alert">
					{t('Browser storage is unavailable or full. Changes may be lost on refresh.')}
				</p>
			)}
			{!running && error && (
				<p
					id={`validation-${id}`}
					role="alert"
					className="text-sm text-red-700 dark:text-red-400"
				>
					{t(error.message, error.parameter ? { name: error.parameter } : undefined)}
				</p>
			)}
			{!running && result && (
				<section
					aria-label={t('API response')}
					className="min-w-0 rounded-lg border border-zinc-200 bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-950"
				>
					<header className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 px-4 py-2 text-sm dark:border-zinc-700">
						<span
							role="status"
							className="flex flex-wrap items-baseline gap-x-3 gap-y-1"
						>
							<span className="font-semibold">{t('API response')}</span>
							<code
								className={
									result.status < 400
										? 'text-green-800 dark:text-green-300'
										: 'text-red-700 dark:text-red-400'
								}
							>
								HTTP {result.status}
							</code>
						</span>
						{result.body && (
							<>
								<select
									aria-label={t('Preview language')}
									className="ml-auto rounded border border-zinc-300 bg-transparent px-1 py-1 text-xs"
									value={previewLanguage}
									onChange={(e) => setPreviewLanguage(e.target.value)}
								>
									<option value="auto">{t('Automatic')}</option>
									{Object.entries(languages).map(([value, label]) => (
										<option key={value} value={value}>
											{label}
										</option>
									))}
								</select>
								<CopyButton
									text={responsePreview.text}
									className="shrink-0 opacity-100!"
								/>
							</>
						)}
					</header>
					{result.status >= 400 && (
						<p
							role="alert"
							className="px-4 pt-3 text-sm text-red-700 dark:text-red-400"
						>
							{t(httpErrors[result.status] ?? 'Request failed')}
						</p>
					)}
					{result.body ? (
						<CodePreview {...responsePreview} />
					) : (
						<p className="p-4 text-sm">{t('Response body is empty.')}</p>
					)}
				</section>
			)}
		</>
	);
};

export const OpenApiTester = ({
	storagePrefix,
	operationId,
	allowedOperations,
	visitedOperations,
	onOperationChange,
}: {
	storagePrefix: string;
	operationId: string;
	allowedOperations?: readonly string[];
	visitedOperations: readonly string[];
	onOperationChange: (operationId: string) => void;
}) => {
	const { locale, t } = useLocale();
	const { data, isFetching, refetch } = useQuery(queryOptions);
	const operations = data?.operations.filter(
		({ id }) => !allowedOperations || allowedOperations.includes(id),
	);
	const active = operations?.find(({ id }) => id === operationId);
	const description =
		active &&
		(openApiDescription(locale, active.id) ??
			active.operation.description ??
			active.operation.summary);
	const model = active?.operation.requestBody?.content?.['application/json']?.schema?.$ref
		?.split('/')
		.pop();
	const definition = model
		? { operation: active?.operation, [model]: data?.schemas[model] }
		: active?.operation;

	return (
		<div className="@container min-w-0 text-zinc-700 dark:text-zinc-300">
			<header className="flex flex-wrap items-center justify-between gap-2 rounded-t-xl border-b border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-700 dark:bg-zinc-800">
				<h3
					id="operation-preview-title"
					className="flex items-center gap-2 font-semibold text-heading dark:text-zinc-100"
				>
					<Icon
						name={IconName.CodeBracket}
						className="size-4 shrink-0 text-green-800 dark:text-green-300"
					/>
					{t('OpenAPI tester')}
				</h3>
				<a
					href={openApiSpec}
					download
					className="inline-flex items-center gap-1.5 rounded text-xs font-medium text-green-800 underline-offset-4 hover:underline dark:text-green-300"
				>
					<Icon name={IconName.Download} className="size-3.5 shrink-0" />
					{t('Download OpenAPI JSON')}
				</a>
			</header>
			<div className="min-w-0 space-y-4 p-4">
				{operations && operations.length > 1 && (
					<label className="block space-y-1.5 text-sm font-medium">
						<span>{t('API operation')}</span>
						<span className="relative block">
							<select
								className={field + ' block appearance-none pr-9 font-mono'}
								value={operationId}
								onChange={(event) => onOperationChange(event.target.value)}
							>
								{operations.map(({ id, method, path }) => (
									<option key={id} value={id}>
										{method.toUpperCase()} {path}
									</option>
								))}
							</select>
							<svg
								aria-hidden="true"
								viewBox="0 0 16 16"
								className="pointer-events-none absolute top-1/2 right-3 size-4 -translate-y-1/2 text-zinc-500 dark:text-zinc-400"
							>
								<path
									d="m5 7 3 3 3-3"
									fill="none"
									stroke="currentColor"
									strokeLinecap="round"
									strokeLinejoin="round"
									strokeWidth="1.5"
								/>
							</svg>
						</span>
					</label>
				)}
				{active ? (
					<>
						<div className="min-w-0 space-y-2 rounded-lg border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-700 dark:bg-zinc-950">
							<div className="flex flex-wrap items-baseline gap-2">
								<code className="rounded-md bg-brand/10 px-2 py-0.5 text-xs font-semibold text-heading dark:text-zinc-100">
									{active.method.toUpperCase()}
								</code>
								<code className="min-w-0 text-sm font-semibold wrap-anywhere text-heading dark:text-zinc-100">
									{active.path}
								</code>
							</div>
							{description && (
								<p className="text-sm leading-relaxed wrap-anywhere">
									{description}
								</p>
							)}
						</div>
						{/* Keep visited forms mounted so drafts and pending responses stay with their operation. */}
						{data?.operations
							.filter(({ id }) => visitedOperations.includes(id))
							.map((op) => (
								<div
									key={op.id}
									hidden={op.id !== operationId}
									className="space-y-4"
								>
									<OperationRequest storagePrefix={storagePrefix} {...op} />
								</div>
							))}
						<details
							key={`definition-${active.id}`}
							className="min-w-0 rounded-lg border border-zinc-200 bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-950"
						>
							<summary className="cursor-pointer px-4 py-2.5 text-sm font-medium">
								{t('API definition')}
							</summary>
							<CodePreview
								text={JSON.stringify(definition, null, 2)}
								language="json"
							/>
						</details>
					</>
				) : isFetching ? (
					<p role="status" className="text-sm">
						{t('Loading…')}
					</p>
				) : (
					<div className="flex flex-wrap items-center gap-3">
						<p role="alert" className="text-sm">
							{t('Unable to load the OpenAPI document.')}
						</p>
						{!data && (
							<Button
								theme={ButtonTheme.Minimal}
								size={Size.SMALL}
								onClick={() => void refetch()}
							>
								{t('Retry')}
							</Button>
						)}
					</div>
				)}
			</div>
		</div>
	);
};
