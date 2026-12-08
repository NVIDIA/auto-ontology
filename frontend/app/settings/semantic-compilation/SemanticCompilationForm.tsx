// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import { distinctValueProbingApi, semanticCompilationApi } from '@/api/settings';
import { formatDate } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { ConfirmModal } from '@/common/modal';
import { Spinner } from '@/common/Spinner';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ToastVariant } from '@/enums/toast';
import { useTranslate } from '@/hooks/useTranslate';

export const SemanticCompilationForm = ({
	initialEnabled,
	initialProbingEnabled,
	hasDatabases,
}: {
	initialEnabled: boolean;
	initialProbingEnabled: boolean;
	hasDatabases: boolean;
}) => {
	const t = useTranslate();
	// Seeded from the server (see page.tsx) so the correct state renders on first
	// paint; updated optimistically and rolled back if the save fails.
	const [enabled, setEnabled] = useState(initialEnabled);
	const [probingEnabled, setProbingEnabled] = useState(initialProbingEnabled);
	const [savingProbing, setSavingProbing] = useState(false);
	const [saving, setSaving] = useState(false);
	const [confirmModalOpen, setConfirmModalOpen] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const [message, setMessage] = useState<string | null>(null);
	const [running, setRunning] = useState(false);
	const [lastSuccessAt, setLastSuccessAt] = useState<string | null>(null);
	const [lastFailureAt, setLastFailureAt] = useState<string | null>(null);
	useEffect(() => {
		semanticCompilationApi
			.getStatus()
			.then((result) => {
				setRunning(result.running);
				setLastSuccessAt(result.last_success_at);
				setLastFailureAt(result.last_failure_at);
			})
			.catch(() => {});
	}, []);
	// Only set when it's more recent than the last success (see history.py),
	// so a stale failure never outlives the run that fixed it.
	const failed = !running && lastFailureAt !== null;
	// Whether semantic_compilation_history has anything to report yet. A newly
	// enabled instance that hasn't finished its first pass has none of these,
	// so there's nothing meaningful to show — surfacing "ready" with a "—"
	// placeholder would be misleading.
	const hasHistory = running || lastSuccessAt !== null || lastFailureAt !== null;

	const handleToggle = async () => {
		if (saving) return;
		const next = !enabled;
		setSaving(true);
		setError(null);
		setMessage(null);
		setEnabled(next);

		try {
			const result = await semanticCompilationApi.setEnabled(next);
			setEnabled(result.enabled);
			setMessage(
				result.enabled
					? t('settingsSemanticCompilation.enabledMessage')
					: t('settingsSemanticCompilation.disabledMessage'),
			);
			if (result.enabled) {
				// Enabling triggers a run immediately (see the PUT route), so by the
				// time this resolves the ingestion service has already inserted a
				// history row and is very likely already running — refresh status
				// so the section appears now instead of only on the next page load.
				semanticCompilationApi
					.getStatus()
					.then((status) => {
						setRunning(status.running);
						setLastSuccessAt(status.last_success_at);
						setLastFailureAt(status.last_failure_at);
					})
					.catch(() => {});
			}
		} catch {
			setEnabled(!next); // roll back the optimistic update
			setError(t('settingsSemanticCompilation.failedToUpdate'));
		} finally {
			setSaving(false);
		}
	};

	const handleProbingToggle = async () => {
		if (savingProbing) return;
		const next = !probingEnabled;
		setSavingProbing(true);
		setError(null);
		setMessage(null);
		setProbingEnabled(next);

		try {
			const result = await distinctValueProbingApi.setEnabled(next);
			setProbingEnabled(result.enabled);
			// No run is triggered: the flag is read at the start of each run, so
			// say when it takes effect rather than implying something happened now.
			setMessage(
				result.enabled
					? t('settingsSemanticCompilation.probingEnabledMessage')
					: t('settingsSemanticCompilation.probingDisabledMessage'),
			);
		} catch {
			setProbingEnabled(!next); // roll back the optimistic update
			setError(t('settingsSemanticCompilation.failedToUpdateProbing'));
		} finally {
			setSavingProbing(false);
		}
	};

	const handleReset = () => {
		setError(null);
		setConfirmModalOpen(false);
		// The ingestion service deletes in the background and answers 202, so the
		// request only starts the reset. Nothing here depends on the response, so
		// it is left unawaited and only a failure to reach the API is surfaced.
		setMessage(t('settingsSemanticCompilation.resetStarted'));
		semanticCompilationApi.reset().catch(() => {
			setMessage(null);
			setError(t('settingsSemanticCompilation.failedToReset'));
		});
	};

	return (
		<div className="h-full overflow-auto p-6">
			<div className="mx-auto max-w-xl">
				<h1 className="mb-1 text-lg font-semibold text-heading dark:text-zinc-100">
					{t('settingsSemanticCompilation.title')}
				</h1>
				<p className="mb-4 text-xs text-secondary">
					{t('settingsSemanticCompilation.description')}
				</p>

				{!hasDatabases && (
					<div className="mb-3 flex items-center rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
						<span className="text-sm font-medium text-heading dark:text-zinc-100">
							{t('settingsSemanticCompilation.connectDataSource')}
						</span>
					</div>
				)}

				{hasDatabases && (
					<>
						{enabled && hasHistory && (
							<div className="mb-3 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
								<div className="flex flex-col">
									<span className="text-sm font-medium text-heading dark:text-zinc-100">
										{running && t('settingsSemanticCompilation.running')}
										{!running && failed && t('settingsSemanticCompilation.failed')}
										{!running && !failed && t('settingsSemanticCompilation.ready')}
									</span>
									<span className="text-xs text-secondary">
										{failed && !running
											? t('settingsSemanticCompilation.lastAttempt', {
													date: formatDate(lastFailureAt as string, 'MMM DD YYYY, HH:mm Z'),
												})
											: t('settingsSemanticCompilation.lastCompilation', {
													date: lastSuccessAt
														? formatDate(lastSuccessAt, 'MMM DD YYYY, HH:mm Z')
														: '—',
												})}
									</span>
								</div>
								{running ? (
									<span title={t('settingsSemanticCompilation.runningTitle')}>
										<Spinner className="h-4 w-4 shrink-0 text-[#76b900]" />
									</span>
								) : failed ? (
									<span
										className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-red-500/15 text-red-600 dark:text-red-400"
										title={t('settingsSemanticCompilation.failedTitle')}
									>
										<Icon name={IconName.Close} className="h-3 w-3" />
									</span>
								) : (
									<span
										className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-[#76b900]/15 text-[#76b900]"
										title={t('settingsSemanticCompilation.readyTitle')}
									>
										<Icon name={IconName.Check} className="h-3 w-3" />
									</span>
								)}
							</div>
						)}

						{!enabled && (
							<div className="mb-3 flex items-center rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
								<span className="text-sm font-medium text-heading dark:text-zinc-100">
									{t('settingsSemanticCompilation.enableHint')}
								</span>
							</div>
						)}

						{/* Above the compilation toggle on purpose: this is a property of
						    how compilation runs, so it can be set before turning
						    compilation on, and stays editable afterwards. */}
						<div className="mb-3 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
							<div className="flex flex-col pr-4">
								<span className="text-sm font-medium text-heading dark:text-zinc-100">
									{t('settingsSemanticCompilation.probingLabel')}
								</span>
								<span className="text-xs text-secondary">
									{probingEnabled
										? t('settingsSemanticCompilation.probingEnabledDescription')
										: t('settingsSemanticCompilation.probingDisabledDescription')}
								</span>
							</div>
							<Toggle
								checked={probingEnabled}
								aria-label={t('settingsSemanticCompilation.probingAriaLabel')}
								disabled={savingProbing}
								onChange={handleProbingToggle}
							/>
						</div>

						<div className="flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
							<div className="flex flex-col">
								<span className="text-sm font-medium text-heading dark:text-zinc-100">
									{t('settingsSemanticCompilation.enableLabel')}
								</span>
								<span className="text-xs text-secondary">
									{enabled ? t('settingsSemanticCompilation.enabledDescription') : t('settingsSemanticCompilation.disabledDescription')}
								</span>
							</div>
							<Toggle
								checked={enabled}
								aria-label={t('settingsSemanticCompilation.enableAriaLabel')}
								disabled={saving}
								onChange={handleToggle}
							/>
						</div>

						{enabled && (
							<div className="mt-3 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
								<div className="flex flex-col">
									<span className="text-sm font-medium text-heading dark:text-zinc-100">
										{t('settingsSemanticCompilation.resetLabel')}
									</span>
									<span className="text-xs text-secondary">
										{t('settingsSemanticCompilation.resetDescription')}
									</span>
								</div>
								<button
									type="button"
									disabled={saving}
									onClick={() => setConfirmModalOpen(true)}
									className="cursor-pointer rounded-lg border border-red-300 px-3 py-1.5 text-sm font-medium text-red-700 transition-colors hover:bg-red-50 disabled:cursor-not-allowed disabled:opacity-50 dark:border-red-900/60 dark:text-red-300 dark:hover:bg-red-950/40"
								>
									{t('settingsSemanticCompilation.resetButton')}
								</button>
							</div>
						)}
					</>
				)}
			</div>

			<ConfirmModal
				open={confirmModalOpen}
				title={t('settingsSemanticCompilation.resetTitle')}
				message={t('settingsSemanticCompilation.resetMessage')}
				confirmLabel={t('settingsSemanticCompilation.resetButton')}
				onConfirm={handleReset}
				onCancel={() => setConfirmModalOpen(false)}
			/>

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
