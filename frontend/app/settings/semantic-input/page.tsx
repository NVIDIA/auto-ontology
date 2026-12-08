// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon, IconName } from '@/common/icons';
import { SkeletonBlock, SkeletonTable } from '@/common/Skeleton';
import { TABLE_THEAD_CLASSNAME } from '@/common/Table';
import { Button } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { ModalCreateNewItem, ConfirmModal } from '@/common/modal';
import { PopoverMenu } from '@/common/PopoverMenu';
import { useTranslate } from '@/hooks/useTranslate';
import { acronymsApi, promptsApi, type Acronym, type Prompt } from '@/api/settings';
import { SkeletonVariant } from '@/enums/skeleton';

type SettingsSectionProps = {
	title: string;
	subtitle: string;
	prompts: Prompt[];
	loading: boolean;
	onCreate: (content: string) => Promise<void>;
	onUpdate: (id: string, content: string) => Promise<void>;
	onDelete: (id: string) => Promise<void>;
};

const PromptEditor = ({
	initialValue,
	onSave,
	onCancel,
}: {
	initialValue: string;
	onSave: (content: string) => void;
	onCancel: () => void;
}) => {
	const t = useTranslate();
	const [value, setValue] = useState(initialValue);
	const textareaRef = useRef<HTMLTextAreaElement>(null);

	useEffect(() => {
		textareaRef.current?.focus();
	}, []);

	return (
		<div className="space-y-3 p-4">
			<div className="rounded-lg border border-zinc-200/90 bg-white p-4 dark:border-zinc-700/90 dark:bg-zinc-900/60">
				<span className="mb-2 block text-xs font-semibold uppercase tracking-wide text-secondary">
					{t('settingsSemanticInput.promptLabel')}
				</span>
				<div className="space-y-2">
					<textarea
						ref={textareaRef}
						value={value}
						onChange={(e) => setValue(e.target.value)}
						rows={3}
						placeholder={t('settingsSemanticInput.promptPlaceholder')}
						className="w-full resize-y rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm leading-relaxed text-body outline-none transition-colors placeholder:text-secondary focus:border-[#76b900] focus:ring-2 focus:ring-[#76b900]/30 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-300 dark:placeholder:text-zinc-600"
					/>
					<div className="flex justify-end gap-2">
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							type="button"
							onClick={onCancel}
						>
						{t('settingsSemanticInput.cancel')}
						</Button>
						<Button
							theme={ButtonTheme.Primary}
							size={Size.SMALL}
							type="button"
							onClick={() => onSave(value)}
						>
						{t('settingsSemanticInput.save')}
						</Button>
					</div>
				</div>
			</div>
		</div>
	);
};

const AcronymRow = ({
	acronym,
	onEdit,
	onDelete,
}: {
	acronym: Acronym;
	onEdit: (a: Acronym) => void;
	onDelete: (a: Acronym) => void;
}) => {
	const t = useTranslate();

	return (
		<tr className="border-b border-zinc-100 transition-colors last:border-b-0 hover:bg-zinc-50/80 dark:border-zinc-800 dark:hover:bg-zinc-900/50">
			<td className="px-3 py-2 font-medium text-heading dark:text-zinc-200">{acronym.name}</td>
			<td className="px-3 py-2 wrap-anywhere text-heading dark:text-zinc-200">
				{acronym.description}
			</td>
			<td className="relative px-2 py-2 text-right">
				<PopoverMenu
					items={[
						{
							label: t('settingsSemanticInput.edit'),
							icon: <Icon name={IconName.Pencil} className="h-3.5 w-3.5" />,
							onClick: () => onEdit(acronym),
						},
						{
							label: t('settingsSemanticInput.delete'),
							icon: <Icon name={IconName.Trash} className="h-3.5 w-3.5" />,
							onClick: () => onDelete(acronym),
							danger: true,
						},
					]}
					trigger={({ toggle }) => (
						<Button
							theme={ButtonTheme.IconNeutral}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={toggle}
						>
							<Icon name={IconName.DotsVertical} className="h-4 w-4" />
						</Button>
					)}
				/>
			</td>
		</tr>
	);
};

const AcronymsSection = () => {
	const t = useTranslate();
	const [acronyms, setAcronyms] = useState<Acronym[]>([]);
	const [loading, setLoading] = useState(true);
	const [modalOpen, setModalOpen] = useState(false);
	const [editingAcronym, setEditingAcronym] = useState<Acronym | null>(null);
	const [confirmDelete, setConfirmDelete] = useState<Acronym | null>(null);
	const [name, setName] = useState('');
	const [description, setDescription] = useState('');
	// The last answer from the name check, keyed by the name it was asked about.
	const [nameCheck, setNameCheck] = useState<{ name: string; exists: boolean } | null>(null);

	const isEditing = editingAcronym !== null;

	// A name is only checked when there is one and it is not the acronym's own.
	const trimmedName = name.trim();
	const needsNameCheck =
		trimmedName !== '' && !(isEditing && trimmedName === editingAcronym.name);
	// Checking is whatever has no answer yet for the name now typed, so it
	// needs no state of its own and cannot be left stuck on by a stale reply.
	const nameCheckSettled = nameCheck?.name === trimmedName;
	const nameExists = needsNameCheck && nameCheckSettled && nameCheck.exists;
	const checkingName = needsNameCheck && !nameCheckSettled;

	const fetchAcronyms = useCallback(async () => {
		setLoading(true);
		try {
			const data = await acronymsApi.get();
			setAcronyms(data);
		} catch {
			setAcronyms([]);
		} finally {
			setLoading(false);
		}
	}, []);

	// First load. `loading` already starts true, so nothing is set up front.
	useEffect(() => {
		let cancelled = false;
		acronymsApi
			.get()
			.then((data) => {
				if (!cancelled) setAcronyms(data);
			})
			.catch(() => {
				if (!cancelled) setAcronyms([]);
			})
			.finally(() => {
				if (!cancelled) setLoading(false);
			});
		return () => {
			cancelled = true;
		};
	}, []);

	useEffect(() => {
		if (!needsNameCheck) return;

		const timer = setTimeout(async () => {
			let exists = false;
			try {
				({ exists } = await acronymsApi.checkName(trimmedName));
			} catch {
				exists = false;
			}
			setNameCheck({ name: trimmedName, exists });
		}, 1000);

		return () => clearTimeout(timer);
	}, [trimmedName, needsNameCheck]);

	const openAddModal = () => {
		setEditingAcronym(null);
		setName('');
		setDescription('');
		setModalOpen(true);
	};

	const openEditModal = (a: Acronym) => {
		setEditingAcronym(a);
		setName(a.name);
		setDescription(a.description);
		setModalOpen(true);
	};

	const handleClose = () => {
		setModalOpen(false);
		setEditingAcronym(null);
		setName('');
		setDescription('');
		setNameCheck(null);
	};

	const canSubmit = name.trim() && description.trim() && !nameExists && !checkingName;

	const handleSubmit = async () => {
		if (!canSubmit) return;
		if (isEditing) {
			await acronymsApi.update(editingAcronym.id, {
				name: name.trim(),
				description: description.trim(),
			});
		} else {
			await acronymsApi.create({ name: name.trim(), description: description.trim() });
		}
		handleClose();
		await fetchAcronyms();
	};

	const handleDelete = async () => {
		if (!confirmDelete) return;
		await acronymsApi.delete(confirmDelete.id);
		setConfirmDelete(null);
		await fetchAcronyms();
	};

	const hasAcronyms = acronyms.length > 0;

	return (
		<div className="rounded-lg border border-zinc-200/90 bg-white/90 p-5 shadow-sm ring-1 ring-zinc-950/[0.04] dark:border-zinc-700/90 dark:bg-zinc-950/50 dark:ring-white/[0.06]">
			<div className="flex items-center justify-between">
				<div className="flex items-baseline gap-2">
				<h2 className="text-sm font-semibold text-heading dark:text-zinc-100">
						{t('settingsSemanticInput.glossaryTitle')}
					</h2>
					<span className="text-sm text-secondary dark:text-zinc-400">
						{t('settingsSemanticInput.glossarySubtitle')}
					</span>
				</div>
				{hasAcronyms && (
					<Button
						theme={ButtonTheme.Soft}
						size={Size.REGULAR}
						type="button"
						onClick={openAddModal}
						iconPosition="left"
					>
						<Icon name={IconName.ChatBubble} className="h-3.5 w-3.5" />
						{t('settingsSemanticInput.add')}
					</Button>
				)}
			</div>

			{loading ? (
				<div className="mt-4" role="status" aria-label={t('settingsSemanticInput.loadingGlossary')}>
					<SkeletonTable columns={3} rows={5} />
				</div>
			) : hasAcronyms ? (
				<div className="mt-4 overflow-visible rounded-md border border-zinc-200/90 dark:border-zinc-700">
					<table className="w-full min-w-[28rem] text-left text-sm">
						<thead>
							<tr className={TABLE_THEAD_CLASSNAME}>
								<th className="px-3 py-2">{t('settingsSemanticInput.columnName')}</th>
								<th className="px-3 py-2">{t('settingsSemanticInput.columnDescription')}</th>
								<th className="w-10" />
							</tr>
						</thead>
						<tbody>
							{acronyms.map((a) => (
								<AcronymRow
									key={a.id}
									acronym={a}
									onEdit={openEditModal}
									onDelete={setConfirmDelete}
								/>
							))}
						</tbody>
					</table>
				</div>
			) : (
				<EmptyState
					variant={EmptyStateVariant.Inline}
					title={t('settingsSemanticInput.noGlossaryYet')}
					action={{
						label: t('settingsSemanticInput.addDefinition'),
						icon: IconName.ChatBubble,
						onClick: openAddModal,
					}}
					className="mt-4 rounded-lg border border-dashed border-zinc-300/90 bg-white/70 dark:border-zinc-600 dark:bg-zinc-900/30"
				/>
			)}

			<ModalCreateNewItem
				open={modalOpen}
				onClose={handleClose}
				title={isEditing ? t('settingsSemanticInput.editGlossaryTitle') : t('settingsSemanticInput.addGlossaryTitle')}
				submitLabel={t('settingsSemanticInput.save')}
				onSubmit={handleSubmit}
				canSubmit={Boolean(canSubmit)}
			>
				<div>
					<label className="mb-1.5 block text-sm font-medium text-heading dark:text-zinc-100">
						{t('settingsSemanticInput.columnName')}
					</label>
					<input
						type="text"
						value={name}
						onChange={(e) => setName(e.target.value)}
						placeholder={t('settingsSemanticInput.namePlaceholder')}
						className={`w-full rounded-lg border bg-white px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary dark:bg-zinc-900 dark:text-zinc-300 dark:placeholder:text-zinc-500 ${nameExists ? 'border-red-400 focus:border-red-500 focus:ring-2 focus:ring-red-500/30 dark:border-red-500 dark:focus:border-red-400 dark:focus:ring-red-400/30' : 'border-zinc-300 focus:border-[#76b900] focus:ring-2 focus:ring-[#76b900]/30 dark:border-zinc-600 dark:focus:border-[#a3d63a] dark:focus:ring-[#a3d63a]/30'}`}
					/>
					{nameExists && (
						<p className="mt-1 text-xs text-red-500 dark:text-red-400">
							{t('settingsSemanticInput.nameExists')}
						</p>
					)}
					{checkingName && name.trim() && (
						<p className="mt-1 text-xs text-secondary dark:text-zinc-500">
							{t('settingsSemanticInput.checkingName')}
						</p>
					)}
				</div>
				<div>
					<label className="mb-1.5 block text-sm font-medium text-heading dark:text-zinc-100">
						{t('settingsSemanticInput.columnDescription')}
					</label>
					<textarea
						value={description}
						onChange={(e) => setDescription(e.target.value)}
						placeholder={t('settingsSemanticInput.descriptionPlaceholder')}
						rows={4}
						className="w-full resize-y rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary focus:border-[#76b900] focus:ring-2 focus:ring-[#76b900]/30 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-300 dark:placeholder:text-zinc-500 dark:focus:border-[#a3d63a] dark:focus:ring-[#a3d63a]/30"
					/>
				</div>
			</ModalCreateNewItem>

			<ConfirmModal
				open={confirmDelete !== null}
				title={t('settingsSemanticInput.deleteAcronymTitle')}
				message={t('settingsSemanticInput.deleteAcronymMessage')}
				confirmLabel={t('settingsSemanticInput.delete')}
				cancelLabel={t('settingsSemanticInput.cancel')}
				onConfirm={handleDelete}
				onCancel={() => setConfirmDelete(null)}
			/>
		</div>
	);
};

const SettingsSection = ({
	title,
	subtitle,
	prompts,
	loading,
	onCreate,
	onUpdate,
	onDelete,
}: SettingsSectionProps) => {
	const t = useTranslate();
	const hasPrompts = prompts.length > 0;
	const [editing, setEditing] = useState(false);

	const handleButtonClick = () => {
		setEditing(true);
	};

	const handleSave = async (content: string) => {
		const trimmed = content.trim();
		if (hasPrompts) {
			if (trimmed) {
				await onUpdate(prompts[0].id, trimmed);
			} else {
				await onDelete(prompts[0].id);
			}
		} else if (trimmed) {
			await onCreate(trimmed);
		}
		setEditing(false);
	};

	const handleCancel = () => {
		setEditing(false);
	};

	return (
		<div className="rounded-lg border border-zinc-200/90 bg-white/90 shadow-sm ring-1 ring-zinc-950/[0.04] dark:border-zinc-700/90 dark:bg-zinc-950/50 dark:ring-white/[0.06]">
			<div className="flex items-center justify-between border-b border-zinc-200/90 px-5 py-3.5 dark:border-zinc-700/90">
				<div className="flex items-baseline gap-2">
					<h2 className="text-sm font-semibold text-heading dark:text-zinc-100">
						{title}
					</h2>
					<span className="text-sm text-secondary dark:text-zinc-400">{subtitle}</span>
				</div>
				<Button
					theme={ButtonTheme.Outline}
					size={Size.SMALL}
					type="button"
					onClick={handleButtonClick}
					iconPosition="left"
				>
					<Icon name={IconName.Pencil} className="h-3.5 w-3.5" />
					{hasPrompts ? t('settingsSemanticInput.edit') : t('settingsSemanticInput.add')}
				</Button>
			</div>

			{editing ? (
				<PromptEditor
					initialValue={hasPrompts ? prompts[0].content : ''}
					onSave={handleSave}
					onCancel={handleCancel}
				/>
			) : hasPrompts ? (
				<div className="space-y-3 p-4">
					<div className="rounded-lg border border-zinc-200/90 bg-white p-4 dark:border-zinc-700/90 dark:bg-zinc-900/60">
						<span className="mb-2 block text-xs font-semibold uppercase tracking-wide text-secondary">
							{t('settingsSemanticInput.promptLabel')}
						</span>
						<p className="whitespace-pre-wrap wrap-anywhere text-sm leading-relaxed text-body dark:text-zinc-300">
							{prompts[0].content}
						</p>
					</div>
				</div>
			) : loading ? (
				<div
					className="space-y-3 rounded-b-lg bg-zinc-50/80 p-4 dark:bg-zinc-900/30"
					role="status"
					aria-label={t('settingsSemanticInput.loadingPrompts')}
				>
					<SkeletonBlock className="h-3 w-20" />
					<SkeletonBlock variant={SkeletonVariant.RECTANGLE} className="h-24 w-full" />
				</div>
			) : (
				<EmptyState
					variant={EmptyStateVariant.Inline}
					icon={IconName.ChatBubble}
					title={t('settingsSemanticInput.noPrompt')}
					className="rounded-b-lg bg-zinc-50/80 dark:bg-zinc-900/30"
				/>
			)}
		</div>
	);
};

export default function SemanticInputSettingsPage() {
	const t = useTranslate();
	const [prompts, setPrompts] = useState<Prompt[]>([]);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<string | null>(null);

	// First load. `loading` starts true and `error` starts null, so nothing is
	// set up front.
	useEffect(() => {
		let cancelled = false;
		promptsApi
			.get()
			.then((data) => {
				if (!cancelled) setPrompts(data);
			})
			.catch(() => {
				if (!cancelled) setError(t('settingsSemanticInput.failedToLoadPrompts'));
			})
			.finally(() => {
				if (!cancelled) setLoading(false);
			});
		return () => {
			cancelled = true;
		};
	}, []);

	const handleCreate = async (content: string) => {
		try {
			setError(null);
			const created = await promptsApi.create({ content });
			setPrompts((prev) => [created, ...prev]);
		} catch {
			setError(t('settingsSemanticInput.failedToCreatePrompt'));
		}
	};

	const handleUpdate = async (id: string, content: string) => {
		try {
			setError(null);
			const updated = await promptsApi.update(id, { content });
			setPrompts((prev) => prev.map((p) => (p.id === id ? updated : p)));
		} catch {
			setError(t('settingsSemanticInput.failedToSavePrompt'));
		}
	};

	const handleDelete = async (id: string) => {
		try {
			setError(null);
			await promptsApi.delete(id);
			setPrompts((prev) => prev.filter((p) => p.id !== id));
		} catch {
			setError(t('settingsSemanticInput.failedToDeletePrompt'));
		}
	};

	return (
		<>
			{error ? (
				<div className="shrink-0 border-b border-red-200/90 bg-red-50 px-7 py-3 text-sm text-red-800 sm:px-10 dark:border-red-900/50 dark:bg-red-950/40 dark:text-red-200">
					{error}
				</div>
			) : null}

			<main className="min-h-0 min-w-0 flex-1 overflow-y-auto bg-[linear-gradient(180deg,rgba(255,255,255,1)_0%,rgba(250,250,250,0.6)_100%)] px-7 py-6 sm:px-10 sm:py-7 dark:bg-[linear-gradient(180deg,rgba(9,9,11,1)_0%,rgba(24,24,27,0.5)_100%)]">
				<div className="w-full space-y-5">
					<SettingsSection
						title={t('settingsSemanticInput.promptsTitle')}
						subtitle={t('settingsSemanticInput.promptsSubtitle')}
						prompts={prompts}
						loading={loading}
						onCreate={handleCreate}
						onUpdate={handleUpdate}
						onDelete={handleDelete}
					/>
					<AcronymsSection />
				</div>
			</main>
		</>
	);
}
