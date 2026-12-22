// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { SettingsSection } from '@/components/settings/SettingsSection';
import { StickyPageHeader } from '@/common/StickyPageHeader';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { useEffect, useState } from 'react';
import { datasources } from '@/api/datasources';
import { modelInterchangeApi } from '@/api/modelInterchange';
import { Button } from '@/common/Button';
import { Checkbox } from '@/common/Checkbox';
import { Radio } from '@/common/Radio';
import { FileUpload } from '@/common/FileUpload';
import { Icon, IconName } from '@/common/icons';
import { ConfirmModal } from '@/common/modal';
import { Spinner } from '@/common/Spinner';
import { SkeletonRows } from '@/common/Skeleton';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ButtonTheme, Size } from '@/enums/button';
import { ModelFormat } from '@/enums/modelInterchange';
import { ToastVariant } from '@/enums/toast';
import { useSmoothProgress } from '@/lib/useSmoothProgress';
import type { Database } from '@/types/datasources';
import type { ImportEntityCounts, ImportSummary } from '@/types/modelInterchange';

const FORMAT_LABEL: Record<ModelFormat, string> = {
	[ModelFormat.AUTO_ONTOLOGY]: 'Native Auto Ontology',
	[ModelFormat.OSSIE]: 'Apache Ossie',
};

const EXPORT_FILENAME: Record<ModelFormat, string> = {
	[ModelFormat.AUTO_ONTOLOGY]: 'auto-ontology-model.yaml',
	[ModelFormat.OSSIE]: 'ossie-model.yaml',
};

// The Ossie semantic model, ontology and mapping, which are separate documents.
const OSSIE_WITH_ONTOLOGY_FILENAME = 'ossie-model.zip';

const FORMAT_OPTIONS: { value: ModelFormat; description: string }[] = [
	{
		value: ModelFormat.AUTO_ONTOLOGY,
		description:
			'Everything Auto Ontology stores, including catalog objects Ossie cannot name.',
	},
	{
		value: ModelFormat.OSSIE,
		description: 'Open Semantic Interchange model, portable to other Ossie tools.',
	},
];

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

const importSummaryText = (summary: ImportSummary): string => {
	const parts = [`Read as ${FORMAT_LABEL[summary.format]}`];
	for (const [key, value] of createdCountEntries(summary.created)) {
		parts.push(`Created ${value} ${key.replace(/_/g, ' ')}`);
	}
	if (summary.embeddings) {
		parts.push(
			summary.embeddings.skipped
				? 'Embeddings skipped (embed API key not configured)'
				: `Embedded ${summary.embeddings.data_rows} data row(s) and ${summary.embeddings.semantic_rows} semantic row(s)`,
		);
	}
	return parts.join('; ');
};

const isYamlFile = (file: File): boolean => /\.ya?ml$/i.test(file.name);

const validateYamlFile = (file: File): string | null =>
	isYamlFile(file) ? null : 'Please choose a .yaml or .yml file.';

export const ImportExportView = () => {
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
	const [importMessage, setImportMessage] = useState<string | null>(null);
	const [importSummary, setImportSummary] = useState<ImportSummary | null>(null);

	useEffect(() => {
		let active = true;
		void (async () => {
			setDatabasesLoading(true);
			const res = await datasources.getDBs();
			if (!active) return;
			if (res.error) {
				setDatabasesError(res.message ?? 'Failed to load databases.');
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

	const toggleSelectAll = () => {
		setSelectedDbIds(allSelected ? new Set() : new Set(databases.map((db) => db.id)));
	};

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
				setExportError(res.message ?? 'Failed to export model.');
				return;
			}
			await exportProgress.complete();
			downloadBlob(
				res.blob,
				withOntology ? OSSIE_WITH_ONTOLOGY_FILENAME : EXPORT_FILENAME[exportFormat],
			);
			setImportMessage(null);
			setExportMessage(
				withOntology
					? `Model exported as ${FORMAT_LABEL[exportFormat]}, with its ontology and mapping.`
					: `Model exported as ${FORMAT_LABEL[exportFormat]}.`,
			);
		} catch {
			exportProgress.fail();
			setExportError('Failed to export model.');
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
			setImportError(res.message ?? 'Failed to import model.');
			return;
		}

		setImportSummary(res.summary);
		// One success toast at a time, so a new one never sits under an old one.
		setExportMessage(null);
		setImportMessage(importSummaryText(res.summary));
		setConfirmImportOpen(false);
		setImportFile(null);
	};

	return (
		<main className="min-h-0 min-w-0 flex-1 overflow-y-auto bg-surface-system p-10">
			<StickyPageHeader contentClassName="max-w-[900px]">
				<div className="flex items-center gap-2">
					<Icon name={IconName.Upload} className="h-6 w-6 shrink-0 text-body" />
					<Text as="h1" variant={TextVariant.PageTitle}>
						Import / Export
					</Text>
				</div>
			</StickyPageHeader>

			<div className="mx-auto flex w-full max-w-[900px] flex-col gap-5">
				<SettingsSection
					title="Export Model"
					bodyClassName="flex flex-col gap-3"
					hint="Download the catalog and semantic layer for the selected databases as a YAML file, or as a .zip when the Ossie ontology is included."
				>
					<fieldset>
						<legend className="text-sm font-semibold text-body">Select Format</legend>
						<div className="mt-3 flex flex-col gap-3">
							{FORMAT_OPTIONS.map(({ value, description }) => (
								<label
									key={value}
									className="flex cursor-pointer items-center gap-3 rounded-lg border border-divider bg-surface-default px-4 py-3"
								>
									<Radio
										name="export-format"
										value={value}
										checked={exportFormat === value}
										onChange={() => setExportFormat(value)}
									/>
									<span className="flex flex-col gap-0.5">
										<span className="block text-sm font-semibold text-body">
											{FORMAT_LABEL[value]}
										</span>
										<span className="block text-xs/[18px] text-secondary">
											{description}
										</span>
									</span>
								</label>
							))}
						</div>
					</fieldset>

					{exportFormat === ModelFormat.OSSIE ? (
						<div className="flex items-center justify-between gap-4 rounded-lg border border-divider bg-surface-default px-4 py-3">
							<div className="flex flex-col gap-0.5">
								<span className="text-sm font-semibold text-body">
									Include Ontology and Mapping
								</span>
								<span className="text-xs/[18px] text-secondary">
									Also exports the terms as an Ossie ontology, with a mapping onto
									the semantic model, as a .zip of three files.
								</span>
							</div>
							<Toggle
								checked={includeOntology}
								aria-label="Include Ontology and Mapping"
								onChange={setIncludeOntology}
							/>
						</div>
					) : null}

					<div className="-mb-2 flex items-center">
						<p className="text-sm font-semibold text-body">Select Data</p>
						{databases.length > 0 ? (
							<button
								type="button"
								onClick={toggleSelectAll}
								className="cursor-pointer p-2 text-sm text-link transition-colors hover:text-link-hover"
							>
								{allSelected ? 'Deselect All' : 'Select All'}
							</button>
						) : null}
					</div>

					{databasesLoading ? (
						<div>
							<SkeletonRows rows={3} />
						</div>
					) : databasesError ? (
						<p className="text-sm text-error-text">{databasesError}</p>
					) : databases.length === 0 ? (
						<p className="text-sm text-secondary">No Databases Found.</p>
					) : (
						<div className="flex max-h-72 flex-col gap-3 overflow-y-auto">
							{databases.map((db) => (
								<label
									key={db.id}
									className="flex cursor-pointer items-center gap-3 rounded-lg border border-divider bg-surface-default px-4 py-3"
								>
									<Checkbox
										checked={selectedDbIds.has(db.id)}
										onChange={() => toggleDatabase(db.id)}
										aria-label={db.name}
									/>
									<span className="flex flex-col gap-0.5">
										<span className="block text-sm font-semibold text-body">
											{db.name}
										</span>
										<span className="block text-xs/[18px] text-secondary">
											{db.description ||
												`${db.num_of_schemas} ${db.num_of_schemas === 1 ? 'schema' : 'schemas'}`}
										</span>
									</span>
								</label>
							))}
						</div>
					)}

					{exportError ? <p className="text-sm text-error-text">{exportError}</p> : null}

					<div className="flex items-center justify-end gap-3">
						{exporting ? (
							<span
								role="status"
								aria-label={`Exporting model, ${Math.round(exportProgress.value)} percent`}
								className="flex items-center gap-2"
							>
								<Spinner aria-hidden />
								<Text
									variant={TextVariant.Body}
									text={`Loading ${Math.round(exportProgress.value)}%`}
								/>
							</span>
						) : null}
						<Button
							theme={ButtonTheme.Primary}
							size={Size.REGULAR}
							type="button"
							onClick={() => {
								void handleExport();
							}}
							disabled={selectedDbIds.size === 0 || exporting || databasesLoading}
							iconPosition="left"
						>
							<Icon name={IconName.Download} className="h-6 w-6" />
							Export
						</Button>
					</div>
				</SettingsSection>

				<SettingsSection
					title="Import Model"
					bodyClassName="flex flex-col gap-3"
					hint="Upload a native Auto Ontology or Apache Ossie model YAML file to write it into the catalog and semantic layer. The format is detected from the file."
				>
					<FileUpload
						value={importFile}
						uploading={importing}
						onChange={handleImportFileChange}
						error={confirmImportOpen ? null : importError}
						success={importSummary && !importFile ? 'File uploaded successfully' : null}
						onError={setImportError}
						validate={validateYamlFile}
						accept=".yaml,.yml"
						description="YAML files (.yaml, .yml)"
						aria-label="Upload a Auto Ontology or Apache Ossie model YAML file"
					/>

					<div className="flex items-center justify-between gap-4 rounded-lg border border-divider bg-surface-default px-4 py-3">
						<div className="flex flex-col gap-0.5">
							<span className="text-sm font-semibold text-body">
								Replace Existing Data
							</span>
							<span className="text-xs/[18px] text-secondary">
								Deletes semantic-layer data for the imported databases that
								isn&apos;t in this file.
							</span>
						</div>
						<Toggle
							checked={replace}
							aria-label="Replace Existing Data"
							onChange={setReplace}
						/>
					</div>

					<div className="flex items-center justify-between gap-4 rounded-lg border border-divider bg-surface-default px-4 py-3">
						<div className="flex flex-col gap-0.5">
							<span className="text-sm font-semibold text-body">
								Regenerate Embeddings
							</span>
							<span className="text-xs/[18px] text-secondary">
								Embeds newly created nodes and pushes them into the vector
								databases.
							</span>
						</div>
						<Toggle
							checked={embed}
							aria-label="Regenerate Embeddings"
							onChange={setEmbed}
						/>
					</div>

					<div className="flex justify-end">
						<Button
							theme={ButtonTheme.Primary}
							size={Size.REGULAR}
							type="button"
							onClick={handleRequestImport}
							disabled={!importFile || importing}
							iconPosition="left"
						>
							<Icon name={IconName.Upload} className="h-6 w-6" />
							Import
						</Button>
					</div>
				</SettingsSection>
			</div>

			<ConfirmModal
				open={confirmImportOpen}
				title="Import Model"
				message={
					<>
						This writes <strong>{importFile?.name}</strong> into the catalog and
						semantic layer.
						{replace ? (
							<>
								{' '}
								Because <strong>Replace Existing Data</strong> is on, semantic-layer
								data for the imported databases that isn&apos;t in this file will be
								deleted. This action cannot be undone.
							</>
						) : null}
					</>
				}
				confirmLabel="Import"
				tone="default"
				icon={IconName.Upload}
				onConfirm={handleConfirmImport}
				onCancel={handleCancelImport}
				confirming={importing}
				error={importError}
			/>

			<Toast
				open={importMessage !== null}
				title={`Model Import ${importSummary ? FORMAT_LABEL[importSummary.format] : ''} successfully:`}
				message={importMessage ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setImportMessage(null)}
			/>

			<Toast
				open={exportMessage !== null}
				message={exportMessage ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setExportMessage(null)}
			/>
		</main>
	);
};
