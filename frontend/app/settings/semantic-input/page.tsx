// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon, IconName } from '@/common/icons';
import { SkeletonBlock, SkeletonTable } from '@/common/Skeleton';
import { ProductSpinner } from '@/common/Spinner';
import { Table, TABLE_CARD_CONTAINER_CLASSNAME } from '@/common/Table';
import type { TableColumn } from '@/types/table';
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
			<div className="rounded-lg border border-zinc-200/90 bg-surface-default p-4 dark:border-zinc-700/90 dark:bg-zinc-900/60">
				<span className="mb-2 block text-xs font-semibold uppercase text-secondary">
					Prompt
				</span>
				<div className="space-y-2">
					<textarea
						ref={textareaRef}
						value={value}
						onChange={(e) => setValue(e.target.value)}
						rows={3}
						placeholder="Enter Your Custom Prompt Prefix…"
						className="w-full resize-y rounded-md border border-zinc-200 bg-surface-default px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary focus:border-action focus:ring-2 focus:ring-action/30 dark:border-zinc-700 dark:bg-zinc-900 dark:placeholder:text-disabled"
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

const acronymColumns = (
	onEdit: (a: Acronym) => void,
	onDelete: (a: Acronym) => void,
): TableColumn<Acronym>[] => [
	{
		key: 'name',
		header: 'Name',
		width: 'w-56',
		className: 'font-semibold',
		cell: (acronym) => acronym.name,
	},
	{
		key: 'description',
		header: 'Description',
		className: 'wrap-anywhere',
		cell: (acronym) => acronym.description,
	},
	{
		key: 'actions',
		header: '',
		width: 'w-14',
		className: 'text-right',
		cell: (acronym) => (
			<PopoverMenu
				items={[
					{
						label: 'Edit',
						icon: <Icon name={IconName.Pencil} className="h-6 w-6" />,
						onClick: () => onEdit(acronym),
					},
					{
						label: 'Delete',
						icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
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
						<Icon name={IconName.DotsVertical} className="h-6 w-6" />
					</Button>
				)}
			/>
		),
	},
];

const AcronymsSection = ({ onLoaded }: { onLoaded: () => void }) => {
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
				if (cancelled) return;
				setLoading(false);
				onLoaded();
			});
		return () => {
			cancelled = true;
		};
	}, [onLoaded]);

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
		<div className="rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b] p-5">
			<div className="flex items-center justify-between">
				<div className="flex items-center gap-2">
					<h2 className="text-sm font-semibold text-heading">Glossary</h2>
					<span className="text-sm text-secondary">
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
						<Icon name={IconName.ChatBubble} className="h-6 w-6" />
						Add
					</Button>
				)}
			</div>

			{loading ? (
				<div className="mt-4" role="status" aria-label="Loading glossary definitions">
					<SkeletonTable columns={3} rows={5} />
				</div>
			) : hasAcronyms ? (
				<Table
					className="mt-4"
					containerClassName={TABLE_CARD_CONTAINER_CLASSNAME}
					columns={acronymColumns(openEditModal, setConfirmDelete)}
					rows={acronyms}
					rowKey={(a) => a.id}
				/>
			) : (
				<EmptyState
					variant={EmptyStateVariant.Inline}
					title="No Glossary Definitions Created Yet"
					action={{
						label: 'Add Definition',
						shadow: false,
						icon: IconName.ChatBubble,
						onClick: openAddModal,
					}}
					className="mt-4 rounded-lg border border-dashed border-zinc-200 bg-surface-default/70 dark:border-zinc-700 dark:bg-zinc-900/30"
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
					<label className="mb-1.5 block text-sm font-semibold text-heading">Name</label>
					<input
						type="text"
						value={name}
						onChange={(e) => setName(e.target.value)}
						placeholder="Name"
						className={`w-full rounded-lg border bg-surface-default px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary dark:bg-zinc-900 ${nameExists ? 'border-error focus:border-error focus:ring-2 focus:ring-error/30 dark:border-error dark:focus:border-error dark:focus:ring-error/30' : 'border-zinc-200 focus:border-action focus:ring-2 focus:ring-action/30 dark:border-zinc-700 dark:focus:border-action dark:focus:ring-action/30'}`}
					/>
					{nameExists && (
						<p className="mt-1 text-xs text-error-text">
							An acronym with this name already exists
						</p>
					)}
					{checkingName && name.trim() && (
						<p className="mt-1 text-xs text-secondary">Checking name…</p>
					)}
				</div>
				<div>
					<label className="mb-1.5 block text-sm font-semibold text-heading">
						Description
					</label>
					<textarea
						value={description}
						onChange={(e) => setDescription(e.target.value)}
						placeholder="Add Short Description"
						rows={4}
						className="w-full resize-y rounded-lg border border-zinc-200 bg-surface-default px-3 py-2 text-sm text-body outline-none transition-colors placeholder:text-secondary focus:border-action focus:ring-2 focus:ring-action/30 dark:border-zinc-700 dark:bg-zinc-900 dark:focus:border-action dark:focus:ring-action/30"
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
		<div className="rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b]">
			<div className="flex items-center justify-between border-b border-zinc-200/90 px-5 py-3.5 dark:border-zinc-700/90">
				<div className="flex items-center gap-2">
					<h2 className="text-sm font-semibold text-heading">{title}</h2>
					<span className="text-sm text-secondary">{subtitle}</span>
				</div>
				<Button
					theme={ButtonTheme.Outline}
					size={Size.SMALL}
					type="button"
					onClick={handleButtonClick}
					iconPosition="left"
				>
					<Icon name={IconName.Pencil} className="h-6 w-6" />
					{hasPrompts ? 'Edit' : 'Add'}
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
					<div className="rounded-lg border border-zinc-200/90 bg-surface-default p-4 dark:border-zinc-700/90 dark:bg-zinc-900/60">
						<span className="mb-2 block text-xs font-semibold uppercase text-secondary">
							Prompt
						</span>
						<p className="whitespace-pre-wrap wrap-anywhere text-sm text-body">
							{prompts[0].content}
						</p>
					</div>
				</div>
			) : loading ? (
				<div
					className="space-y-3 rounded-b-lg bg-zinc-50/80 p-4 dark:bg-zinc-900/30"
					role="status"
					aria-label="Loading custom prompts"
				>
					<SkeletonBlock className="h-3 w-20" />
					<SkeletonBlock variant={SkeletonVariant.RECTANGLE} className="h-24 w-full" />
				</div>
			) : (
				<EmptyState
					variant={EmptyStateVariant.Inline}
					icon={IconName.ChatBubble}
					title="No Prompt"
					className="rounded-b-lg bg-zinc-50/80 dark:bg-zinc-900/30"
				/>
			)}
		</div>
	);
};

export default function SemanticInputSettingsPage() {
	const [prompts, setPrompts] = useState<Prompt[]>([]);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<string | null>(null);
	// Each section reads its own list, so the page is shown once both have arrived.
	const [acronymsLoaded, setAcronymsLoaded] = useState(false);
	const markAcronymsLoaded = useCallback(() => setAcronymsLoaded(true), []);
	const ready = !loading && acronymsLoaded;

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
				<div className="shrink-0 border-b border-error-bg bg-error-bg px-7 py-3 text-sm text-error-text sm:px-10 dark:border-error-bg dark:bg-error-bg">
					{error}
				</div>
			) : null}

			<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system p-10">
				{/* Nothing of the page is shown until both lists are known, so the
				    title and empty sections do not flash before the data replaces
				    them. The sections stay mounted, hidden, because they do the loading. */}
				{!ready && (
					<div className="flex flex-1 items-center justify-center">
						<ProductSpinner aria-label="Loading semantic input" />
					</div>
				)}
				<div className={`mx-auto w-full max-w-[900px] space-y-5 ${ready ? '' : 'hidden'}`}>
					<div className="flex items-center gap-3">
						<Icon
							name={IconName.SemanticFabric}
							className="h-6 w-6 shrink-0 text-body"
						/>
						<h1 className="text-xl font-semibold text-heading">Semantic Input</h1>
					</div>
					<SettingsSection
						title="Custom Prompts"
						subtitle="Default prompt prefixes automatically applied to all user prompts in this account"
						prompts={prompts}
						loading={loading}
						onCreate={handleCreate}
						onUpdate={handleUpdate}
						onDelete={handleDelete}
					/>
					<AcronymsSection onLoaded={markAcronymsLoaded} />
				</div>
			</main>
		</>
	);
}
