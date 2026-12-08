// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import { datasources } from '@/api/datasources';
import { modelInterchangeApi } from '@/api/modelInterchange';
import { Button } from '@/common/Button';
import { FileUpload } from '@/common/FileUpload';
import { Icon, IconName } from '@/common/icons';
import { ConfirmModal } from '@/common/modal';
import { ProgressBar } from '@/common/ProgressBar';
import { SkeletonRows } from '@/common/Skeleton';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ButtonTheme, Size } from '@/enums/button';
import { ModelFormat } from '@/enums/modelInterchange';
import { ToastVariant } from '@/enums/toast';
import { useSmoothProgress } from '@/lib/useSmoothProgress';
import type { Translate } from '@/i18n/translate';
import { useTranslate } from '@/hooks/useTranslate';
import type { Database } from '@/types/datasources';
import type { ImportEntityCounts, ImportSummary } from '@/types/modelInterchange';

const EXPORT_FILENAME: Record<ModelFormat, string> = {
	[ModelFormat.AUTO_ONTOLOGY]: 'auto-ontology-model.yaml',
	[ModelFormat.OSSIE]: 'ossie-model.yaml',
};

// The Ossie semantic model, ontology and mapping, which are separate documents.
const OSSIE_WITH_ONTOLOGY_FILENAME = 'ossie-model.zip';

const downloadBlob = (blob: Blob, filename: string) => {
	const url = URL.createObjectURL(blob);
	const link = document.createElement('a');
	link.href = url;
	link.download = filename;
	document.body.appendChild(link);
	link.click();
	link.remove();
	URL.revokeObjectURL(url);
};

const createdCountEntries = (counts: ImportEntityCounts): [string, number][] =>
	Object.entries(counts).filter(([, value]) => value > 0);

const checkboxClassName = 'h-4 w-4 rounded border-zinc-300 text-[#76b900] focus:ring-[#76b900]/30';

const radioClassName = 'mt-0.5 h-4 w-4 border-zinc-300 text-[#76b900] focus:ring-[#76b900]/30';

const isYamlFile = (file: File): boolean => /\.ya?ml$/i.test(file.name);

const validateYamlFile = (file: File, t: Translate): string | null =>
	isYamlFile(file) ? null : t('settingsImportExport.invalidFile');

export const ImportExportView = () => {
	const t = useTranslate();
	const [databases, setDatabases] = useState<Database[]>([]);
	const [databasesLoading, setDatabasesLoading] = useState(true);
	const [databasesError, setDatabasesError] = useState<string | null>(null);
	const [selectedDbIds, setSelectedDbIds] = useState<Set<string>>(new Set());

	const [exportFormat, setExportFormat] = useState<ModelFormat>(ModelFormat.AUTO_ONTOLOGY);
	const [includeOntology, setIncludeOntology] = useState(true);
	const [exporting, setExporting] = useState(false);
	const [exportError, setExportError] = useState<string | null>(null);
	const [exportMessage, setExportMessage] = useState<string | null>(null);
	const exportProgress = useSmoothProgress();

	const [importFile, setImportFile] = useState<File | null>(null);
	const [replace, setReplace] = useState(true);
	const [embed, setEmbed] = useState(true);
	const [confirmImportOpen, setConfirmImportOpen] = useState(false);
	const [importing, setImporting] = useState(false);
	const [importError, setImportError] = useState<string | null>(null);
	const [importSummary, setImportSummary] = useState<ImportSummary | null>(null);

	useEffect(() => {
		let active = true;
		void (async () => {
			setDatabasesLoading(true);
			const res = await datasources.getDBs();
			if (!active) return;
			if (res.error) {
				setDatabasesError(res.message ?? t('settingsImportExport.failedToLoadDatabases'));
				setDatabases([]);
			} else {
				const data = res.data ?? [];
				setDatabasesError(null);
				setDatabases(data);
				// Default to exporting everything.
				setSelectedDbIds(new Set(data.map((db) => db.id)));
			}
			setDatabasesLoading(false);
		})();
		return () => {
			active = false;
		};
	}, []);

	const allSelected = databases.length > 0 && selectedDbIds.size === databases.length;

	const toggleDatabase = (id: string) => {
		setSelectedDbIds((prev) => {
			const next = new Set(prev);
			if (next.has(id)) {
				next.delete(id);
			} else {
				next.add(id);
			}
			return next;
		});
	};

	const toggleSelectAll = () => {
		setSelectedDbIds(allSelected ? new Set() : new Set(databases.map((db) => db.id)));
	};

	const handleExport = async () => {
		if (selectedDbIds.size === 0 || exporting) return;
		const withOntology = exportFormat === ModelFormat.OSSIE && includeOntology;
		setExporting(true);
		setExportError(null);
		// The YAML arrives in one response, so this eases toward 90% while we
		// wait, then `complete()` snaps to 100% when the file is ready.
		exportProgress.start({
			tauMs:
				2200 + selectedDbIds.size * 450 + (exportFormat === ModelFormat.OSSIE ? 1200 : 0),
		});
		try {
			const res = await modelInterchangeApi.exportModel(
				Array.from(selectedDbIds),
				exportFormat,
				withOntology,
			);
			if (res.error) {
				exportProgress.fail();
				setExportError(res.message ?? t('settingsImportExport.failedToExport'));
				return;
			}
			await exportProgress.complete();
			downloadBlob(
				res.blob,
				withOntology ? OSSIE_WITH_ONTOLOGY_FILENAME : EXPORT_FILENAME[exportFormat],
			);
			const formatLabel = exportFormat === ModelFormat.AUTO_ONTOLOGY ? t('settingsImportExport.formatNative') : t('settingsImportExport.formatOssie');
			setExportMessage(
				withOntology
					? t('settingsImportExport.exportedWithOntology', { format: formatLabel })
					: t('settingsImportExport.exported', { format: formatLabel }),
			);
		} catch {
			exportProgress.fail();
			setExportError(t('settingsImportExport.failedToExport'));
		} finally {
			setExporting(false);
		}
	};

	const handleImportFileChange = (file: File | null) => {
		setImportFile(file);
		setImportError(null);
		setImportSummary(null);
	};

	const handleRequestImport = () => {
		if (!importFile || importing) return;
		setImportError(null);
		setConfirmImportOpen(true);
	};

	const handleCancelImport = () => {
		if (importing) return;
		setConfirmImportOpen(false);
	};

	const handleConfirmImport = async () => {
		if (!importFile) return;
		setImporting(true);
		setImportError(null);
		const res = await modelInterchangeApi.importModel(importFile, { replace, embed });
		setImporting(false);

		if (res.error) {
			setImportError(res.message ?? t('settingsImportExport.failedToImport'));
			return;
		}

		setImportSummary(res.summary);
		setConfirmImportOpen(false);
		setImportFile(null);
	};

	return (
		<div className="mx-auto w-full max-w-2xl space-y-6">
			<h1 className="text-lg font-semibold text-heading dark:text-zinc-100">
				{t('settingsImportExport.title')}
			</h1>

			<section className="rounded-lg border border-zinc-200 p-5 dark:border-zinc-700">
				<h2 className="text-sm font-semibold text-heading dark:text-zinc-100">
					{t('settingsImportExport.exportTitle')}
				</h2>
				<p className="mt-1 text-xs text-secondary">
					{t('settingsImportExport.exportDescription')}
				</p>

				<fieldset className="mt-4">
					<legend className="text-xs font-medium text-heading dark:text-zinc-200">
						{t('settingsImportExport.formatLabel')}
					</legend>
					<div className="mt-2 grid gap-2 sm:grid-cols-2">
						{[ModelFormat.AUTO_ONTOLOGY, ModelFormat.OSSIE].map((value) => (
							<label
								key={value}
								className="flex cursor-pointer items-start gap-2 rounded-lg border border-zinc-200 px-3 py-2 hover:bg-zinc-50 dark:border-zinc-700 dark:hover:bg-zinc-800/80"
							>
								<input
									type="radio"
									name="export-format"
									value={value}
									checked={exportFormat === value}
									onChange={() => setExportFormat(value)}
									className={radioClassName}
								/>
								<span>
									<span className="block text-sm font-medium text-heading dark:text-zinc-100">
										{value === ModelFormat.AUTO_ONTOLOGY ? t('settingsImportExport.formatNative') : t('settingsImportExport.formatOssie')}
									</span>
									<span className="block text-xs text-secondary">
										{value === ModelFormat.AUTO_ONTOLOGY ? t('settingsImportExport.formatNativeDescription') : t('settingsImportExport.formatOssieDescription')}
									</span>
								</span>
							</label>
						))}
					</div>
				</fieldset>

				{exportFormat === ModelFormat.OSSIE ? (
					<div className="mt-3 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
						<div className="flex flex-col">
							<span className="text-sm font-medium text-heading dark:text-zinc-100">
								{t('settingsImportExport.includeOntology')}
							</span>
							<span className="text-xs text-secondary">
								{t('settingsImportExport.includeOntologyDescription')}
							</span>
						</div>
						<Toggle
							checked={includeOntology}
							aria-label={t('settingsImportExport.includeOntology')}
							onChange={setIncludeOntology}
						/>
					</div>
				) : null}

				{databasesLoading ? (
					<div className="mt-4">
						<SkeletonRows rows={3} />
					</div>
				) : databasesError ? (
					<p className="mt-4 text-sm text-red-600 dark:text-red-400">{databasesError}</p>
				) : databases.length === 0 ? (
					<p className="mt-4 text-sm text-secondary">{t('settingsImportExport.noDatabases')}</p>
				) : (
					<div className="mt-4 space-y-2">
						<label className="flex cursor-pointer items-center gap-3 rounded-md px-2 py-1.5 hover:bg-zinc-50 dark:hover:bg-zinc-800/80">
							<input
								type="checkbox"
								checked={allSelected}
								onChange={toggleSelectAll}
								className={checkboxClassName}
							/>
							<span className="text-sm font-medium text-heading dark:text-zinc-200">
								{allSelected ? t('settingsImportExport.deselectAll') : t('settingsImportExport.selectAll')}
							</span>
						</label>
						<div className="max-h-56 overflow-y-auto rounded-md border border-zinc-100 dark:border-zinc-800">
							{databases.map((db) => (
								<label
									key={db.id}
									className="flex cursor-pointer items-center gap-3 border-b border-zinc-100 px-3 py-2 last:border-b-0 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:bg-zinc-800/80"
								>
									<input
										type="checkbox"
										checked={selectedDbIds.has(db.id)}
										onChange={() => toggleDatabase(db.id)}
										className={checkboxClassName}
									/>
									<span className="text-sm text-heading dark:text-zinc-200">
										{db.name}
									</span>
								</label>
							))}
						</div>
					</div>
				)}

				{exportError ? (
					<p className="mt-3 text-sm text-red-600 dark:text-red-400">{exportError}</p>
				) : null}

				{exporting ? (
					<ProgressBar
						value={exportProgress.value}
						showValue
						label={t('settingsImportExport.exporting')}
						className="mt-4"
						aria-label={`Exporting model, ${Math.round(exportProgress.value)} percent`}
					/>
				) : null}

				<div className="mt-4 flex justify-end">
					<Button
						theme={ButtonTheme.Primary}
						size={Size.REGULAR}
						type="button"
						onClick={() => {
							void handleExport();
						}}
						disabled={selectedDbIds.size === 0 || exporting || databasesLoading}
						loading={exporting}
						iconPosition="left"
					>
						<Icon name={IconName.Download} className="h-4 w-4" />
						{exporting ? t('settingsImportExport.exportingButton') : t('settingsImportExport.exportButton')}
					</Button>
				</div>
			</section>

			<section className="rounded-lg border border-zinc-200 p-5 dark:border-zinc-700">
				<h2 className="text-sm font-semibold text-heading dark:text-zinc-100">
					{t('settingsImportExport.importTitle')}
				</h2>
				<p className="mt-1 text-xs text-secondary">
					{t('settingsImportExport.importDescription')}
				</p>

				<FileUpload
					value={importFile}
					onChange={handleImportFileChange}
					onError={setImportError}
					validate={(file) => validateYamlFile(file, t)}
					accept=".yaml,.yml"
					description="YAML (.yaml, .yml)"
					aria-label="Upload a Auto Ontology or Apache Ossie model YAML file"
					className="mt-4"
				/>

				{importError && !confirmImportOpen ? (
					<p className="mt-2 text-sm text-red-600 dark:text-red-400">{importError}</p>
				) : null}

				<div className="mt-4 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
					<div className="flex flex-col">
							<span className="text-sm font-medium text-heading dark:text-zinc-100">
								{t('settingsImportExport.replaceExisting')}
							</span>
							<span className="text-xs text-secondary">
								{t('settingsImportExport.replaceExistingDescription')}
							</span>
					</div>
					<Toggle
						checked={replace}
							aria-label={t('settingsImportExport.replaceExisting')}
						onChange={setReplace}
					/>
				</div>

				<div className="mt-3 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
					<div className="flex flex-col">
							<span className="text-sm font-medium text-heading dark:text-zinc-100">
								{t('settingsImportExport.regenerateEmbeddings')}
							</span>
							<span className="text-xs text-secondary">
								{t('settingsImportExport.regenerateEmbeddingsDescription')}
							</span>
					</div>
					<Toggle
						checked={embed}
							aria-label={t('settingsImportExport.regenerateEmbeddings')}
						onChange={setEmbed}
					/>
				</div>

				{importSummary ? (
					<div className="mt-3 rounded-lg border border-[#76b900]/30 bg-[#76b900]/5 p-3 text-xs text-body dark:text-zinc-300">
						<p className="font-medium text-heading dark:text-zinc-100">
							{t('settingsImportExport.importSummary')}
						</p>
						<ul className="mt-1.5 space-y-0.5">
							<li>Read as {importSummary.format === ModelFormat.AUTO_ONTOLOGY ? t('settingsImportExport.formatNative') : t('settingsImportExport.formatOssie')}</li>
							{createdCountEntries(importSummary.created).map(([key, value]) => (
								<li key={key}>
									Created {value} {key.replace(/_/g, ' ')}
								</li>
							))}
							{importSummary.embeddings ? (
								<li>
									{importSummary.embeddings.skipped
										? 'Embeddings skipped (embed API key not configured).'
										: `Embedded ${importSummary.embeddings.data_rows} data row(s) and ${importSummary.embeddings.semantic_rows} semantic row(s).`}
								</li>
							) : null}
						</ul>
					</div>
				) : null}

				<div className="mt-4 flex justify-end">
					<Button
						theme={ButtonTheme.Primary}
						size={Size.REGULAR}
						type="button"
						onClick={handleRequestImport}
						disabled={!importFile || importing}
						iconPosition="left"
					>
						<Icon name={IconName.Upload} className="h-4 w-4" />
						{t('settingsImportExport.importButton')}
					</Button>
				</div>
			</section>

			<ConfirmModal
				open={confirmImportOpen}
				title={t('settingsImportExport.importConfirmTitle')}
				message={
					<>
						{t('settingsImportExport.importConfirmMessage', { filename: importFile?.name ?? '' })}
						{replace ? (
							<>
								{t('settingsImportExport.importConfirmReplace')}
							</>
						) : null}
					</>
				}
				confirmLabel={t('settingsImportExport.importButton')}
				tone="danger"
				onConfirm={handleConfirmImport}
				onCancel={handleCancelImport}
				confirming={importing}
				error={importError}
			/>

			<Toast
				open={exportMessage !== null}
				message={exportMessage ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setExportMessage(null)}
			/>
		</div>
	);
};
