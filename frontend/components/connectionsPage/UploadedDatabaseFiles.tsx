// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
'use client';

import { useEffect, useMemo, useState } from 'react';
import { Button } from '@/common/Button';
import { InputsSearch } from '@/common/InputsSearch';
import { ButtonTheme, Size } from '@/enums/button';
import type { RetainedUpload } from '@/types/connection';
import { ConnectionType, connectionDisplayName } from '@/enums/connection';
import { uploadName, uploadVersion } from '@/lib/database-uploads';
import {
	defaultRetainedFilePreferences,
	readRetainedFilePreferences,
	sortOptions,
	writeRetainedFilePreferences,
} from '@/lib/retained-file-preferences';

const sizeUnits = ['byte', 'kilobyte', 'megabyte', 'gigabyte', 'terabyte', 'petabyte'] as const;
const selectClassName =
	'rounded-lg border border-zinc-300 bg-white px-2 py-2 focus-visible:outline-[#76b900] dark:border-zinc-600 dark:bg-zinc-900';

export const formatUploadSize = (bytes: number) => {
	let size = bytes;
	let unit = 0;
	while (size >= 1000 && unit < sizeUnits.length - 1) {
		size /= 1000;
		unit++;
	}
	return new Intl.NumberFormat(undefined, {
		style: 'unit',
		unit: sizeUnits[unit],
		unitDisplay: 'short',
		maximumFractionDigits: 2,
	}).format(size);
};

export const formatTotalUploadSize = (files: readonly RetainedUpload[]) =>
	formatUploadSize(files.reduce((total, file) => total + file.size, 0));

export const RetainedFileDetails = ({
	file,
	showVersion,
}: {
	file: RetainedUpload;
	showVersion: boolean;
}) => {
	return (
		<>
			<span className="break-all font-medium">{uploadName(file.file_path)}</span>
			<span className="text-xs text-secondary dark:text-zinc-400">
				{connectionDisplayName[file.kind]} ·{' '}
				{new Date(file.modified_at * 1000).toLocaleString()} · {formatUploadSize(file.size)}
				{showVersion && ' · ' + uploadVersion(file.file_path)}
			</span>
		</>
	);
};

export const RetainedFiles = ({
	files,
	userId,
	showTypeFilter,
	checked,
	onCheckedChange,
	onCleanup,
	onSelect,
}: {
	files: RetainedUpload[];
	userId: string | undefined;
	showTypeFilter: boolean;
	checked: ReadonlySet<string>;
	onCheckedChange: (paths: Set<string>) => void;
	onCleanup: (files: RetainedUpload[]) => void;
	onSelect: (file: RetainedUpload) => void;
}) => {
	const [preferences, setPreferences] = useState(() => readRetainedFilePreferences(userId));
	const [noticePhase, setNoticePhase] = useState<'hidden' | 'visible' | 'fading'>('hidden');
	useEffect(() => {
		if (noticePhase === 'hidden') return;
		const timer =
			noticePhase === 'visible'
				? window.setTimeout(() => setNoticePhase('fading'), 3000)
				: window.setTimeout(() => setNoticePhase('hidden'), 150);
		return () => window.clearTimeout(timer);
	}, [noticePhase]);

	const { filters, sort } = preferences;
	const changePreferences = (next: typeof preferences) => {
		setNoticePhase('hidden');
		setPreferences(next);
		writeRetainedFilePreferences(userId, next);
	};
	const changeSelection = (paths: Set<string>) => {
		setNoticePhase('hidden');
		onCheckedChange(paths);
	};
	const filenameCollator = useMemo(
		() => new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' }),
		[],
	);
	if (!files.length) return null;
	const matchingFiles = ({ name, kind }: typeof filters) => {
		const query = name.trim().normalize().toLowerCase();
		return files.filter(
			(file) =>
				(!showTypeFilter || !kind || file.kind === kind) &&
				uploadName(file.file_path).normalize().toLowerCase().includes(query),
		);
	};
	const visible = matchingFiles(filters).sort((a, b) => {
		const comparison =
			sort.field === 'name'
				? filenameCollator.compare(uploadName(a.file_path), uploadName(b.file_path))
				: a[sort.field] - b[sort.field];
		return sort.direction * comparison;
	});
	const selected = visible.filter((file) => checked.has(file.file_path));
	const countVisibility = {
		hidden: 'visible',
		visible: 'invisible',
		fading: 'motion-safe:invisible',
	}[noticePhase];
	const resetDisabled =
		selected.length === 0 &&
		filters.name === defaultRetainedFilePreferences.filters.name &&
		filters.kind === defaultRetainedFilePreferences.filters.kind &&
		sort === defaultRetainedFilePreferences.sort;
	const changeFilters = (next: typeof filters) => {
		changePreferences({ filters: next, sort });
		onCheckedChange(
			new Set(
				matchingFiles(next)
					.map((file) => file.file_path)
					.filter((path) => checked.has(path)),
			),
		);
	};
	const toggleFile = (path: string) => {
		const next = new Set(checked);
		if (next.has(path)) next.delete(path);
		else next.add(path);
		changeSelection(next);
	};
	const nameCounts = new Map<string, number>();
	for (const file of files) {
		const name = uploadName(file.file_path);
		nameCounts.set(name, (nameCounts.get(name) ?? 0) + 1);
	}
	return (
		<section className="mx-2 mb-3 rounded-lg border border-zinc-200 p-3 dark:border-zinc-700">
			<div className="flex flex-wrap items-center justify-between gap-2">
				<h4 className="text-sm font-medium text-heading dark:text-zinc-200">
					Reuse a retained database file
				</h4>
				<div className="flex flex-wrap items-center gap-1">
					<Button
						theme={ButtonTheme.Minimal}
						size={Size.SMALL}
						disabled={selected.length === visible.length}
						onClick={() =>
							changeSelection(new Set(visible.map((file) => file.file_path)))
						}
					>
						Select all
					</Button>
					<Button
						theme={ButtonTheme.Minimal}
						size={Size.SMALL}
						disabled={!selected.length}
						onClick={() => changeSelection(new Set())}
					>
						Deselect all
					</Button>
					<Button
						theme={ButtonTheme.DangerOutline}
						size={Size.SMALL}
						disabled={!selected.length}
						onClick={() => onCleanup(selected)}
					>
						<span className="grid tabular-nums">
							<span aria-hidden="true" className="invisible col-start-1 row-start-1">
								Delete selected files ({files.length})
							</span>
							<span className="col-start-1 row-start-1">
								Delete selected files
								{selected.length > 0 && ` (${selected.length})`}
							</span>
						</span>
					</Button>
				</div>
			</div>
			<div className="mt-2 flex flex-wrap items-center gap-2">
				<InputsSearch
					value={filters.name}
					onChange={(name) => changeFilters({ ...filters, name })}
					placeholder="Search by filename"
					aria-label="Search by filename"
					className="min-h-11 min-w-0 grow basis-full sm:basis-40 [&_input]:min-w-0"
				/>
				{showTypeFilter && (
					<label className="flex max-w-full items-center gap-2 text-sm text-body dark:text-zinc-300">
						Database type
						<select
							className={`${selectClassName} w-32 min-w-0`}
							value={filters.kind}
							onChange={(event) =>
								changeFilters({ ...filters, kind: event.target.value })
							}
						>
							<option value="">All types</option>
							{[ConnectionType.DUCKDB, ConnectionType.SQLITE].map((kind) => (
								<option key={kind} value={kind}>
									{connectionDisplayName[kind]}
								</option>
							))}
						</select>
					</label>
				)}
				<label className="flex max-w-full items-center gap-2 text-sm text-body dark:text-zinc-300">
					Sort by
					<select
						className={`${selectClassName} w-60 min-w-0`}
						value={sort.label}
						onChange={(event) =>
							changePreferences({
								filters,
								sort: sortOptions[event.currentTarget.selectedIndex],
							})
						}
					>
						{sortOptions.map((option) => (
							<option key={option.label} value={option.label}>
								{option.label}
							</option>
						))}
					</select>
				</label>
				<Button
					theme={ButtonTheme.Minimal}
					size={Size.SMALL}
					disabled={resetDisabled}
					onClick={() => {
						changePreferences(defaultRetainedFilePreferences);
						onCheckedChange(new Set());
						setNoticePhase('visible');
					}}
				>
					Reset
				</Button>
			</div>
			<p
				role="status"
				className="@container mt-2 grid min-h-[1lh] text-sm text-secondary dark:text-zinc-400"
			>
				<span
					className={`col-start-1 row-start-1 flex flex-col gap-x-1 tabular-nums @lg:flex-row ${countVisibility}`}
				>
					<span>
						{`Files shown: ${visible.length} (${formatTotalUploadSize(visible)}),`}
					</span>
					<span>
						{`Selected: ${selected.length} (${formatTotalUploadSize(selected)})`}
					</span>
				</span>
				{noticePhase !== 'hidden' && (
					<span
						className={`col-start-1 row-start-1 motion-safe:transition-opacity motion-safe:duration-150 ${
							noticePhase === 'fading'
								? 'opacity-0 motion-reduce:hidden'
								: 'opacity-100 motion-safe:starting:opacity-0'
						}`}
					>
						Default settings restored
					</span>
				)}
			</p>
			<ul className="mt-2 flex max-h-36 flex-col gap-1 overflow-y-auto">
				{visible.map((file) => {
					const path = file.file_path;
					const name = uploadName(path);
					const showVersion = (nameCounts.get(name) ?? 0) > 1;
					return (
						<li key={path} className="flex items-center">
							<label className="flex shrink-0 cursor-pointer items-center p-2">
								<input
									type="checkbox"
									className="accent-[#76b900]"
									checked={checked.has(path)}
									onChange={() => toggleFile(path)}
									aria-label={`Select ${
										showVersion ? `${name} (${uploadVersion(path)})` : name
									} for deletion`}
								/>
							</label>
							<button
								type="button"
								onClick={() => onSelect(file)}
								className="flex min-w-0 flex-1 items-center gap-2 rounded px-2 py-1 text-left text-sm hover:bg-zinc-100 focus-visible:ring-2 focus-visible:ring-[#76b900] dark:hover:bg-zinc-700"
							>
								<span className="min-w-0 flex-1">
									<RetainedFileDetails file={file} showVersion={showVersion} />
								</span>
								<span className="shrink-0 font-medium text-[#76b900]">Reuse</span>
							</button>
						</li>
					);
				})}
			</ul>
			{!visible.length && (
				<div className="flex flex-wrap items-center gap-2 px-2 text-sm text-secondary dark:text-zinc-400">
					<p role="status">No files match these filters.</p>
					<Button
						theme={ButtonTheme.Minimal}
						size={Size.SMALL}
						onClick={() =>
							changeFilters({ name: '', kind: showTypeFilter ? '' : filters.kind })
						}
					>
						Clear filters
					</Button>
				</div>
			)}
		</section>
	);
};

export const UploadCleanupChoice = ({
	paths,
	remove,
	onChange,
	disabled,
}: {
	paths: string[];
	remove: boolean;
	onChange: (remove: boolean) => void;
	disabled: boolean;
}) => {
	return (
		<div className="mt-3 space-y-2">
			<ul className="max-h-32 list-disc overflow-y-auto pl-5">
				{paths.map((path) => (
					<li key={path}>
						{uploadName(path)}{' '}
						{paths.filter((item) => uploadName(item) === uploadName(path)).length >
							1 && (
							<span className="text-xs text-secondary">{uploadVersion(path)}</span>
						)}
					</li>
				))}
			</ul>
			<label className="flex items-center gap-2 font-medium">
				<input
					type="checkbox"
					checked={remove}
					disabled={disabled}
					onChange={(event) => onChange(event.target.checked)}
					className="accent-[#76b900]"
				/>
				Delete uploaded files from the server
			</label>
			<p className="text-xs text-secondary dark:text-zinc-400">
				Kept files are available the next time you create a connection.
			</p>
		</div>
	);
};
