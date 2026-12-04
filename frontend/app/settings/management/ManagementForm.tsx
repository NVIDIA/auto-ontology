// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { Tooltip } from '@nvidia/foundations-react-core';
import { featureFlagsApi } from '@/api/settings';
import { Icon, IconName } from '@/common/icons';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ToastVariant } from '@/enums/toast';
import { FEATURE_FLAG_DETAILS, type FeatureFlagKey } from '@/lib/featureFlags';
import { SemanticCompilationPanel } from './SemanticCompilationPanel';
import { SqlQueryTimeoutCard } from './SqlQueryTimeoutCard';

const PAGE_HINT =
	"Turn features on or off for the whole instance. A change is saved immediately and overrides the deployment's environment and defaults.";

const SEMANTIC_COMPILATION_KEY = 'semantic_compilation_enabled' satisfies FeatureFlagKey;

// Shown in the Agent section with the SQL timeout instead of their registry group.
const AGENT_FLAGS: FeatureFlagKey[] = [
	'visualization_enabled',
	'kumo_prediction_enabled',
	'conversation_verify_enabled',
];

// Groups in the order their first flag appears in the registry. Semantic
// Compilation and the agent flags are left out: they get their own sections.
const FLAG_GROUPS = (Object.keys(FEATURE_FLAG_DETAILS) as FeatureFlagKey[])
	.filter((key) => key !== SEMANTIC_COMPILATION_KEY && !AGENT_FLAGS.includes(key))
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
	const router = useRouter();
	const [flags, setFlags] = useState(initialFlags);
	const [saving, setSaving] = useState<Set<FeatureFlagKey>>(() => new Set());
	const [error, setError] = useState<string | null>(null);
	const [message, setMessage] = useState<string | null>(null);
	// Bumped only after an enable save returns, so the status panel refetches
	// once the compilation trigger has been accepted. Watching `enabled` would
	// fetch on the optimistic flip, before that trigger exists.
	const [compilationStatusNonce, setCompilationStatusNonce] = useState(0);

	const showMessage = (text: string) => {
		setError(null);
		setMessage(text);
	};
	const showError = (text: string) => {
		setMessage(null);
		setError(text);
	};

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
			showError(res.message ?? `Failed to update ${name}. Please try again.`);
			return;
		}
		if (key === SEMANTIC_COMPILATION_KEY && res.enabled) {
			setCompilationStatusNonce((nonce) => nonce + 1);
		}
		showMessage(`${name} ${res.enabled ? 'enabled' : 'disabled'}.`);
		// The nav and Discovery filters are server-rendered from these flags.
		router.refresh();
	};

	const renderFlagCard = (key: FeatureFlagKey) => {
		const { name, description } = FEATURE_FLAG_DETAILS[key];
		return (
			<div
				key={key}
				className="flex items-center justify-between rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b] px-4 py-3"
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
		<section key={group.name}>
			<h2 className="mb-2 text-base font-semibold text-heading dark:text-zinc-100">
				{group.name}
			</h2>
			<div className="flex flex-col gap-3">{group.keys.map(renderFlagCard)}</div>
		</section>
	);

	return (
		<div className="h-full overflow-auto p-6 pt-[100px]">
			<div className="mx-auto max-w-[900px]">
				<div className="mb-12 flex items-center gap-2">
					<Icon name={IconName.Settings} className="h-6 w-6 shrink-0 text-body" />
					<h1 className="text-xl font-semibold text-heading dark:text-zinc-100">
						Configuration
					</h1>
					<Tooltip
						slotContent={PAGE_HINT}
						side="bottom"
						align="start"
						className="z-[1000] max-w-[min(360px,90vw)] rounded-lg border border-zinc-200 bg-white p-2 text-xs leading-5 text-body shadow-xl dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300"
					>
						<button
							type="button"
							aria-label={PAGE_HINT}
							className="flex cursor-pointer items-center text-secondary transition-colors hover:text-heading dark:hover:text-zinc-100"
						>
							<Icon name={IconName.Info} className="h-6 w-6" />
						</button>
					</Tooltip>
				</div>

				<div className="flex flex-col gap-12">
					{GROUPS_BEFORE_COMPILATION.map(renderFlagGroup)}

					<section>
						<h2 className="mb-1 text-base font-semibold text-heading dark:text-zinc-100">
							Semantic Compilation
						</h2>
						<p className="mb-3 text-xs text-secondary">
							When enabled, the ingestion service compiles the semantic layer for
							every connected database on startup and once every 24 hours. Enabling it
							also triggers a compilation run immediately.
						</p>
						<SemanticCompilationPanel
							enabled={flags[SEMANTIC_COMPILATION_KEY]}
							statusNonce={compilationStatusNonce}
							hasDatabases={hasDatabases}
							onMessage={showMessage}
							onError={showError}
						>
							<div className="flex items-center justify-between rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b] px-4 py-3">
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

					<section>
						<h2 className="mb-2 text-base font-semibold text-heading dark:text-zinc-100">
							Agent
						</h2>
						<div className="flex flex-col gap-3">
							{AGENT_FLAGS.map(renderFlagCard)}
							<SqlQueryTimeoutCard
								initialSeconds={initialTimeoutSeconds}
								onError={showError}
							/>
						</div>
					</section>
				</div>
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
