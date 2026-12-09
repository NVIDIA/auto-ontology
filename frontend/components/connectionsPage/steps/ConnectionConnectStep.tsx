// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Checkbox } from '@/common/Checkbox';
import { Dropdown, TextInput, Textarea } from '@/common/Input';
import type { ChangeEvent } from 'react';
import { ProductSpinner } from '@/common/Spinner';
import { Button } from '@/common/Button';
import { DatabaseFileField } from './DatabaseFileField';
import { Size, ButtonTheme } from '@/enums/button';
import {
	connectionFieldIsVisible,
	connectionFieldsFor,
	connectionDisplayName,
	type ConnectionFieldKey,
	type ConnectionType,
} from '@/enums/connection';

const EMPTY_KEYS: ReadonlySet<ConnectionFieldKey> = new Set();

export type ConnectionConnectStepProps = {
	connectionType: ConnectionType;
	values: Partial<Record<ConnectionFieldKey, string>>;
	onUploaded: (path: string) => void;
	onUploadingChange: (uploading: boolean) => void;
	onFieldChange: (key: ConnectionFieldKey, value: string) => void;
	/** Shown but not editable — the connection's identity on the backend. */
	readOnlyKeys?: ReadonlySet<ConnectionFieldKey>;
	/** Blank keeps the stored value, so these are never required. */
	keepCurrentKeys?: ReadonlySet<ConnectionFieldKey>;
	loading?: boolean;
	testSuccessMessage?: string | null;
	onTestConnection?: () => void;
	testDisabled?: boolean;
	testingConnection?: boolean;
};

export const ConnectionConnectStep = ({
	connectionType,
	values,
	onUploaded,
	onUploadingChange,
	onFieldChange,
	readOnlyKeys = EMPTY_KEYS,
	keepCurrentKeys = EMPTY_KEYS,
	loading = false,
	testSuccessMessage = null,
	onTestConnection,
	testDisabled = false,
	testingConnection = false,
}: ConnectionConnectStepProps) => {
	if (loading) {
		return (
			<div className="flex flex-1 items-center justify-center">
				<ProductSpinner aria-label="Loading connection" />
			</div>
		);
	}

	const testButtonDisabled = testDisabled || testingConnection;
	const fields = connectionFieldsFor(connectionType).filter((field) =>
		connectionFieldIsVisible(connectionType, field, values),
	);

	return (
		<div className="flex flex-1 flex-col gap-4 p-2">
			<p className="text-sm text-body dark:text-secondary">
				Connect to {connectionDisplayName[connectionType]}
			</p>
			<div className="flex w-full flex-col gap-3">
				{fields.map((field) => {
					const onChange = ({
						target,
					}: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
						onFieldChange(field.key, target.value);
					const inputClassName =
						'rounded-lg border border-zinc-200 bg-surface-default px-3 py-2 font-mono text-sm text-heading outline-none focus:border-action focus:ring-2 focus:ring-action/30 dark:border-zinc-700 dark:bg-zinc-900';

					if (field.key === 'file_path') {
						return (
							<DatabaseFileField
								key={connectionType}
								onUploaded={onUploaded}
								onUploadingChange={onUploadingChange}
								type={connectionType}
								field={field}
								value={values.file_path ?? ''}
								onChange={(value) => onFieldChange('file_path', value)}
								className={inputClassName}
							/>
						);
					}

					if (field.options != null) {
						return (
							<label key={field.key} className="flex flex-col gap-1.5">
								<span className="text-sm font-medium text-heading dark:text-zinc-200">
									{field.label}
								</span>
								<Dropdown
									value={values[field.key] ?? field.defaultValue ?? ''}
									options={field.options}
									onChange={(next) => onFieldChange(field.key, next)}
									data-testid={`connection-field-${field.key}`}
								/>
								{field.hint != null && (
									<span className="text-xs text-secondary">{field.hint}</span>
								)}
							</label>
						);
					}

					// Boolean fields render as a checkbox; the modal stores every
					// value as a string, so 'true'/'' is the on/off representation.
					if (field.boolean) {
						return (
							<label key={field.key} className="flex flex-col gap-1.5">
								<span className="flex items-center gap-2 text-sm font-semibold text-heading">
									<Checkbox
										checked={values[field.key] === 'true'}
										onChange={(checked) =>
											onFieldChange(field.key, checked ? 'true' : '')
										}
										data-testid={`connection-field-${field.key}`}
										aria-label={field.label}
									/>
									{field.label}
								</span>
								{field.hint != null && (
									<span className="text-xs text-secondary">{field.hint}</span>
								)}
							</label>
						);
					}

					// File fields carry the picked file's bytes as base64 so the
					// keystore travels with the connection instead of having to
					// exist at a path on the server.
					if (field.file) {
						const onFile = async ({ target }: ChangeEvent<HTMLInputElement>) => {
							const picked = target.files?.[0];
							if (!picked) {
								onFieldChange(field.key, '');
								return;
							}
							const bytes = new Uint8Array(await picked.arrayBuffer());
							let binary = '';
							bytes.forEach((byte) => {
								binary += String.fromCharCode(byte);
							});
							onFieldChange(field.key, window.btoa(binary));
						};
						const encoded = values[field.key] ?? '';
						return (
							<label key={field.key} className="flex flex-col gap-1.5">
								<span className="text-sm font-semibold text-heading">
									{field.label}
									{field.optional ? null : (
										<span className="ml-0.5 text-error-text">*</span>
									)}
								</span>
								<input
									type="file"
									accept={field.fileAccept}
									onChange={onFile}
									data-testid={`connection-field-${field.key}`}
									className={`${inputClassName} file:mr-3 file:rounded-md file:border-0 file:bg-zinc-100 file:px-3 file:py-1 file:text-sm dark:file:bg-zinc-800 dark:file:text-body`}
								/>
								{encoded !== '' && (
									<span className="flex items-center gap-2 text-xs text-secondary">
										{`Loaded ${Math.round((encoded.length * 3) / 4 / 1024)} KB`}
										{field.optional && (
											// An edit form restores the saved file with the input
											// itself empty, so leaving the input alone keeps it;
											// this is the only way back to no file.
											<Button
												theme={ButtonTheme.Minimal}
												size={Size.SMALL}
												type="button"
												onClick={({ currentTarget }) => {
													const input = currentTarget
														.closest('label')
														?.querySelector<HTMLInputElement>(
															'input[type="file"]',
														);
													if (input) input.value = '';
													onFieldChange(field.key, '');
												}}
												data-testid={`connection-field-${field.key}-remove`}
											>
												Remove
											</Button>
										)}
									</span>
								)}
								{field.hint != null && (
									<span className="text-xs text-secondary">{field.hint}</span>
								)}
							</label>
						);
					}

					const readOnly = readOnlyKeys.has(field.key);
					const keepsCurrent = keepCurrentKeys.has(field.key);
					return (
						<label key={field.key} className="flex flex-col gap-1.5">
							<span className="text-sm font-semibold text-heading">
								{field.label}
								{field.optional || keepsCurrent ? null : (
									<span className="ml-0.5 text-error-text">*</span>
								)}
							</span>
							{field.multiline ? (
								// A PEM key is multi-line, and its newlines are
								// significant, so it cannot use a text input.
								<Textarea
									value={values[field.key] ?? ''}
									onChange={onChange}
									placeholder={field.placeholder}
									rows={5}
									spellCheck={false}
									readOnly={readOnly}
									data-testid={`connection-field-${field.key}`}
								/>
							) : (
								<TextInput
									type={field.secret ? 'password' : 'text'}
									value={values[field.key] ?? ''}
									onChange={onChange}
									placeholder={field.placeholder}
									autoComplete={field.secret ? 'new-password' : 'off'}
									readOnly={readOnly}
									data-testid={`connection-field-${field.key}`}
								/>
							)}
							{keepsCurrent && (
								<span className="text-xs text-secondary">
									Leave empty to keep the stored value.
								</span>
							)}
							{field.hint != null && (
								<span className="text-xs text-secondary">{field.hint}</span>
							)}
						</label>
					);
				})}
			</div>
			<div className="mt-auto flex flex-col items-start">
				{onTestConnection != null && (
					<Button
						theme={ButtonTheme.Outline}
						size={Size.REGULAR}
						type="button"
						onClick={onTestConnection}
						disabled={testButtonDisabled}
					>
						{testingConnection ? 'Test Connection…' : 'Test Connection'}
					</Button>
				)}
				{testSuccessMessage != null && (
					<p className="text-sm text-action-fill dark:text-action-text">
						{testSuccessMessage}
					</p>
				)}
			</div>
		</div>
	);
};
