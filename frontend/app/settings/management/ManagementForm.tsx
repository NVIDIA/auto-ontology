// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { featureFlagsApi } from '@/api/settings';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ToastVariant } from '@/enums/toast';
import { FEATURE_FLAG_DETAILS, type FeatureFlagKey } from '@/lib/featureFlags';
import { SemanticCompilationPanel } from './SemanticCompilationPanel';
import { SqlQueryTimeoutCard } from './SqlQueryTimeoutCard';

const SEMANTIC_COMPILATION_KEY = 'semantic_compilation_enabled' satisfies FeatureFlagKey;

// Registered, but not offered as a toggle here; they keep resolving from their
// env var or registry default.
const HIDDEN_FLAGS = new Set<FeatureFlagKey>([
	'ask_question_enabled',
	'information_questions_enabled',
	'export_ao_model_enabled',
	'import_ao_model_enabled',
	'export_ossie_model_enabled',
	'import_ossie_model_enabled',
	'glossary_configuration_enabled',
	'custom_domain_prompts_enabled',
	'sql_attributes_from_history_enabled',
	'rules_based_taxonomy_labels_enabled',
]);

// Shown in the Agent section with the SQL timeout instead of their registry group.
const AGENT_FLAGS: FeatureFlagKey[] = ['visualization_enabled', 'kumo_prediction_enabled'];

// Groups in the order their first flag appears in the registry. Semantic
// Compilation and the agent flags are left out: they get their own sections.
const FLAG_GROUPS = (Object.keys(FEATURE_FLAG_DETAILS) as FeatureFlagKey[])
	.filter(
		(key) =>
			key !== SEMANTIC_COMPILATION_KEY &&
			!HIDDEN_FLAGS.has(key) &&
			!AGENT_FLAGS.includes(key),
	)
	.reduce<{ name: string; keys: FeatureFlagKey[] }[]>((groups, key) => {
		const { group } = FEATURE_FLAG_DETAILS[key];
		const existing = groups.find((entry) => entry.name === group);
		if (existing) existing.keys.push(key);
		else groups.push({ name: group, keys: [key] });
		return groups;
	}, []);

// Rendered above the Semantic Compilation section; every other group follows it.
const CATALOG_INGEST_GROUP = 'Catalog Ingest';
const GROUPS_BEFORE_COMPILATION = FLAG_GROUPS.filter(
	(group) => group.name === CATALOG_INGEST_GROUP,
);
const GROUPS_AFTER_COMPILATION = FLAG_GROUPS.filter((group) => group.name !== CATALOG_INGEST_GROUP);

export const ManagementForm = ({
	initialFlags,
	initialTimeoutSeconds,
	hasDatabases,
}: {
	initialFlags: Record<FeatureFlagKey, boolean>;
	initialTimeoutSeconds: number;
	hasDatabases: boolean;
}) => {
	// Seeded from the server (see page.tsx) so the correct state renders on first
	// paint; updated optimistically and rolled back if the save fails.
	const [flags, setFlags] = useState(initialFlags);
	const [saving, setSaving] = useState<Set<FeatureFlagKey>>(() => new Set());
	const [error, setError] = useState<string | null>(null);
	const [message, setMessage] = useState<string | null>(null);

	const setSavingKey = (key: FeatureFlagKey, isSaving: boolean) =>
		setSaving((current) => {
			const next = new Set(current);
			if (isSaving) next.add(key);
			else next.delete(key);
			return next;
		});

	const handleToggle = async (key: FeatureFlagKey) => {
		if (saving.has(key)) return;
		const next = !flags[key];
		const { name } = FEATURE_FLAG_DETAILS[key];
		setSavingKey(key, true);
		setError(null);
		setMessage(null);
		setFlags((current) => ({ ...current, [key]: next }));

		const res = await featureFlagsApi.setEnabled(key, next);
		setSavingKey(key, false);

		if (res.error) {
			setFlags((current) => ({ ...current, [key]: !next })); // roll back
			setError(res.message ?? `Failed to update ${name}. Please try again.`);
			return;
		}
		setMessage(`${name} ${res.enabled ? 'enabled' : 'disabled'}.`);
	};

	const renderFlagCard = (key: FeatureFlagKey) => {
		const { name, description } = FEATURE_FLAG_DETAILS[key];
		return (
			<div
				key={key}
				className="flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700"
			>
				<div className="flex flex-col pr-4">
					<span className="text-sm font-medium text-heading dark:text-zinc-100">
						{name}
					</span>
					<span className="text-xs text-secondary">{description}</span>
				</div>
				<Toggle
					checked={flags[key]}
					aria-label={name}
					disabled={saving.has(key)}
					onChange={() => handleToggle(key)}
				/>
			</div>
		);
	};

	const renderFlagGroup = (group: { name: string; keys: FeatureFlagKey[] }) => (
		<section key={group.name} className="mb-6">
			<h2 className="mb-2 text-sm font-semibold text-heading dark:text-zinc-100">
				{group.name}
			</h2>
			<div className="grid grid-cols-1 gap-3 md:grid-cols-2">
				{group.keys.map(renderFlagCard)}
			</div>
		</section>
	);

	return (
		<div className="h-full overflow-auto p-6">
			<div className="mx-auto max-w-4xl">
				<h1 className="mb-1 text-lg font-semibold text-heading dark:text-zinc-100">
					Management
				</h1>
				<p className="mb-4 text-xs text-secondary">
					Turn features on or off for the whole instance. A change is saved immediately
					and overrides the deployment&apos;s environment and defaults.
				</p>

				{GROUPS_BEFORE_COMPILATION.map(renderFlagGroup)}

				<section className="mb-6">
					<h2 className="mb-1 text-sm font-semibold text-heading dark:text-zinc-100">
						Semantic Compilation
					</h2>
					<p className="mb-3 text-xs text-secondary">
						When enabled, the ingestion service compiles the semantic layer for every
						connected database on startup and once every 24 hours. Enabling it also
						triggers a compilation run immediately.
					</p>
					<SemanticCompilationPanel
						enabled={flags[SEMANTIC_COMPILATION_KEY]}
						hasDatabases={hasDatabases}
						onMessage={setMessage}
						onError={setError}
					>
						<div className="flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
							<div className="flex flex-col pr-4">
								<span className="text-sm font-medium text-heading dark:text-zinc-100">
									Enable Semantic Compilation
								</span>
								<span className="text-xs text-secondary">
									{flags[SEMANTIC_COMPILATION_KEY]
										? 'Running on the 24h schedule.'
										: 'Currently off.'}
								</span>
							</div>
							<Toggle
								checked={flags[SEMANTIC_COMPILATION_KEY]}
								aria-label="Enable Semantic Compilation"
								disabled={saving.has(SEMANTIC_COMPILATION_KEY)}
								onChange={() => handleToggle(SEMANTIC_COMPILATION_KEY)}
							/>
						</div>
					</SemanticCompilationPanel>
				</section>

				{GROUPS_AFTER_COMPILATION.map(renderFlagGroup)}

				<section className="mb-6">
					<h2 className="mb-2 text-sm font-semibold text-heading dark:text-zinc-100">
						Agent
					</h2>
					<div className="grid grid-cols-1 gap-3 md:grid-cols-2">
						{AGENT_FLAGS.map(renderFlagCard)}
						{/* Not a flag, and its input and Save button need the full width. */}
						<div className="md:col-span-2">
							<SqlQueryTimeoutCard
								initialSeconds={initialTimeoutSeconds}
								onError={setError}
							/>
						</div>
					</div>
				</section>
			</div>

			<Toast
				open={error !== null}
				message={error ?? ''}
				variant={ToastVariant.Error}
				onClose={() => setError(null)}
			/>
			<Toast
				open={message !== null}
				message={message ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setMessage(null)}
			/>
		</div>
	);
};
