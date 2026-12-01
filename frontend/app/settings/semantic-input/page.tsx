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
	const [value, setValue] = useState(initialValue);
	const textareaRef = useRef<HTMLTextAreaElement>(null);

	useEffect(() => {
		textareaRef.current?.focus();
	}, []);

	return (
		<div className="space-y-3 p-4">
			<div className="rounded-lg border border-zinc-200/90 bg-white p-4 dark:border-zinc-700/90 dark:bg-zinc-900/60">
				<span className="mb-2 block text-xs font-semibold uppercase tracking-wide text-secondary">
					Prompt
				</span>
				<div className="space-y-2">
					<textarea
						ref={textareaRef}
						value={value}
						onChange={(e) => setValue(e.target.value)}
						rows={3}
						placeholder="Enter Your Custom Prompt Prefix…"
						className="w-full resize-y rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm leading-relaxed text-body outline-none transition-colors placeholder:text-secondary focus:border-[#76b900] focus:ring-2 focus:ring-[#76b900]/30 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-300 dark:placeholder:text-zinc-600"
					/>
					<div className="flex justify-end gap-2">
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							type="button"
							onClick={onCancel}
						>
							Cancel
						</Button>
						<Button
							theme={ButtonTheme.Primary}
							size={Size.SMALL}
							type="button"
							onClick={() => onSave(value)}
						>
							Save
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
}) => (
	<tr className="border-b border-zinc-100 transition-colors last:border-b-0 hover:bg-zinc-50/80 dark:border-zinc-800 dark:hover:bg-zinc-900/50">
		<td className="px-3 py-2 font-medium text-heading dark:text-zinc-200">{acronym.name}</td>
		<td className="px-3 py-2 wrap-anywhere text-heading dark:text-zinc-200">
			{acronym.description}
		</td>
		<td className="relative px-2 py-2 text-right">
			<PopoverMenu
				items={[
					{
						label: 'Edit',
						icon: <Icon name={IconName.Pencil} className="h-3.5 w-3.5" />,
						onClick: () => onEdit(acronym),
					},
					{
						label: 'Delete',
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

const AcronymsSection = () => {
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
						Glossary
					</h2>
					<span className="text-sm text-secondary dark:text-zinc-400">
						Define definitions for your account, department, or database context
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
						Add
					</Button>
				)}
			</div>

			{loading ? (
				<div className="mt-4" role="status" aria-label="Loading glossary definitions">
					<SkeletonTable columns={3} rows={5} />
				</div>
			) : hasAcronyms ? (
				<div className="mt-4 overflow-visible rounded-md border border-zinc-200/90 dark:border-zinc-700">
					<table className="w-full min-w-[28rem] text-left text-sm">
						<thead>
							<tr className={TABLE_THEAD_CLASSNAME}>
								<th className="px-3 py-2">Name</th>
								<th className="px-3 py-2">Description</th>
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
					title="No Glossary Definitions Created Yet"
					action={{
						label: 'Add Definition',
						icon: IconName.ChatBubble,
						onClick: openAddModal,
					}}
					className="mt-4 rounded-lg border border-dashed border-zinc-300/90 bg-white/70 dark:border-zinc-600 dark:bg-zinc-900/30"
				/>
			)}

			<ModalCreateNewItem
				open={modalOpen}
				onClose={handleClose}
				title={isEditing ? 'Edit Glossary Definition' : 'Add Glossary Definition'}
				submitLabel="Save"
				onSubmit={handleSubmit}
				canSubmit={Boolean(canSubmit)}
			>
				<div>
					<label className="mb-1.5 block text-sm font-medium text-heading dark:text-zinc-100">
						Name
					</label>
					<input
						type="text"
						value={name}
						onChange={(e) => setName(e.target.value)}
						placeholder="Name"
						className={`w-full rounded-lg border bg-white px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary dark:bg-zinc-900 dark:text-zinc-300 dark:placeholder:text-zinc-500 ${nameExists ? 'border-red-400 focus:border-red-500 focus:ring-2 focus:ring-red-500/30 dark:border-red-500 dark:focus:border-red-400 dark:focus:ring-red-400/30' : 'border-zinc-300 focus:border-[#76b900] focus:ring-2 focus:ring-[#76b900]/30 dark:border-zinc-600 dark:focus:border-[#a3d63a] dark:focus:ring-[#a3d63a]/30'}`}
					/>
					{nameExists && (
						<p className="mt-1 text-xs text-red-500 dark:text-red-400">
							An acronym with this name already exists
						</p>
					)}
					{checkingName && name.trim() && (
						<p className="mt-1 text-xs text-secondary dark:text-zinc-500">
							Checking name…
						</p>
					)}
				</div>
				<div>
					<label className="mb-1.5 block text-sm font-medium text-heading dark:text-zinc-100">
						Description
					</label>
					<textarea
						value={description}
						onChange={(e) => setDescription(e.target.value)}
						placeholder="Add Short Description"
						rows={4}
						className="w-full resize-y rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary focus:border-[#76b900] focus:ring-2 focus:ring-[#76b900]/30 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-300 dark:placeholder:text-zinc-500 dark:focus:border-[#a3d63a] dark:focus:ring-[#a3d63a]/30"
					/>
				</div>
			</ModalCreateNewItem>

			<ConfirmModal
				open={confirmDelete !== null}
				title="Delete Acronym"
				message="Are you sure you want to delete this acronym? This action cannot be undone."
				onConfirm={handleDelete}
				onCancel={() => setConfirmDelete(null)}
			/>
		</div>
	);
};

const PromptCard = ({
	prompt,
	onEdit,
	onDelete,
}: {
	prompt: Prompt;
	onEdit: (p: Prompt) => void;
	onDelete: (p: Prompt) => void;
}) => (
	<div className="rounded-lg border border-zinc-200/90 bg-white p-4 dark:border-zinc-700/90 dark:bg-zinc-900/60">
		<div className="flex items-start justify-between gap-2">
			<div className="min-w-0 flex-1">
				<span className="mb-2 block text-xs font-semibold uppercase tracking-wide text-secondary">
					Prompt
				</span>
				<p className="whitespace-pre-wrap wrap-anywhere text-sm leading-relaxed text-body dark:text-zinc-300">
					{prompt.content}
				</p>
			</div>
			<PopoverMenu
				items={[
					{
						label: 'Edit',
						icon: <Icon name={IconName.Pencil} className="h-3.5 w-3.5" />,
						onClick: () => onEdit(prompt),
					},
					{
						label: 'Delete',
						icon: <Icon name={IconName.Trash} className="h-3.5 w-3.5" />,
						onClick: () => onDelete(prompt),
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
		</div>
	</div>
);

const SettingsSection = ({
	title,
	subtitle,
	prompts,
	loading,
	onCreate,
	onUpdate,
	onDelete,
}: SettingsSectionProps) => {
	const hasPrompts = prompts.length > 0;
	const [editingId, setEditingId] = useState<string | null>(null);
	const [confirmDelete, setConfirmDelete] = useState<Prompt | null>(null);

	const isCreating = editingId === '__new__';

	const handleAdd = () => setEditingId('__new__');

	const handleEdit = (prompt: Prompt) => setEditingId(prompt.id);

	const handleSave = async (content: string) => {
		const trimmed = content.trim();
		if (isCreating) {
			if (trimmed) await onCreate(trimmed);
		} else if (editingId) {
			if (trimmed) {
				await onUpdate(editingId, trimmed);
			} else {
				await onDelete(editingId);
			}
		}
		setEditingId(null);
	};

	const handleCancel = () => setEditingId(null);

	const handleDeleteConfirm = async () => {
		if (confirmDelete) {
			await onDelete(confirmDelete.id);
			setConfirmDelete(null);
		}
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
					onClick={handleAdd}
					iconPosition="left"
				>
					<Icon name={IconName.Plus} className="h-3.5 w-3.5" />
					Add
				</Button>
			</div>

			{loading ? (
				<div
					className="space-y-3 rounded-b-lg bg-zinc-50/80 p-4 dark:bg-zinc-900/30"
					role="status"
					aria-label="Loading custom prompts"
				>
					<SkeletonBlock className="h-3 w-20" />
					<SkeletonBlock variant={SkeletonVariant.RECTANGLE} className="h-24 w-full" />
				</div>
			) : (
				<div className="space-y-3 p-4">
					{isCreating && (
						<PromptEditor initialValue="" onSave={handleSave} onCancel={handleCancel} />
					)}
					{hasPrompts ? (
						prompts.map((prompt) =>
							editingId === prompt.id ? (
								<PromptEditor
									key={prompt.id}
									initialValue={prompt.content}
									onSave={handleSave}
									onCancel={handleCancel}
								/>
							) : (
								<PromptCard
									key={prompt.id}
									prompt={prompt}
									onEdit={handleEdit}
									onDelete={setConfirmDelete}
								/>
							),
						)
					) : !isCreating ? (
						<EmptyState
							variant={EmptyStateVariant.Inline}
							icon={IconName.ChatBubble}
							title="No Prompt"
							className="rounded-b-lg bg-zinc-50/80 dark:bg-zinc-900/30"
						/>
					) : null}
				</div>
			)}

			<ConfirmModal
				open={confirmDelete !== null}
				title="Delete Prompt"
				message="Are you sure you want to delete this custom prompt? This action cannot be undone."
				onConfirm={handleDeleteConfirm}
				onCancel={() => setConfirmDelete(null)}
			/>
		</div>
	);
};

export default function SemanticInputSettingsPage() {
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
				if (!cancelled) setError('Failed to load custom prompts.');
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
			setError('Failed to create custom prompt.');
		}
	};

	const handleUpdate = async (id: string, content: string) => {
		try {
			setError(null);
			const updated = await promptsApi.update(id, { content });
			setPrompts((prev) => prev.map((p) => (p.id === id ? updated : p)));
		} catch {
			setError('Failed to save custom prompt.');
		}
	};

	const handleDelete = async (id: string) => {
		try {
			setError(null);
			await promptsApi.delete(id);
			setPrompts((prev) => prev.filter((p) => p.id !== id));
		} catch {
			setError('Failed to delete custom prompt.');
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
						title="Custom Prompts"
						subtitle="Default prompt prefixes automatically applied to all user prompts in this account"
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
