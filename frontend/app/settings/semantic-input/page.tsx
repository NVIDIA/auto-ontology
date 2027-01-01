// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { TextInput, Textarea } from '@/common/Input';
import { SettingsSection } from '@/components/settings/SettingsSection';
import { StickyPageHeader } from '@/common/StickyPageHeader';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Icon, IconName } from '@/common/icons';
import { SkeletonBlock, SkeletonTable } from '@/common/Skeleton';
import { ProductSpinner, Spinner } from '@/common/Spinner';
import { Table, TABLE_CARD_CONTAINER_CLASSNAME } from '@/common/Table';
import type { TableColumn } from '@/types/table';
import { Button } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { ModalCreateNewItem, ConfirmModal } from '@/common/modal';
import { PopoverMenu } from '@/common/PopoverMenu';
import { acronymsApi, promptsApi, supplementsApi, type Acronym, type Prompt } from '@/api/settings';
import { SupplementLinks } from '@/components/settings/SupplementLinks';
import { promptsAfterFailedCreate } from '@/lib/customPrompts';
import { enrichmentLinks } from '@/lib/supplements';
import { SkeletonVariant } from '@/enums/skeleton';
import type { SupplementEnrichment } from '@/types/supplements';

const ENRICHMENTS_QUERY_KEY = ['supplements', 'enrichments'];

type CustomPromptsSectionProps = {
	title: string;
	subtitle: string;
	prompts: Prompt[];
	loading: boolean;
	/** Each resolves true when the write went through, so the editor stays open on false. */
	onCreate: (content: string) => Promise<boolean>;
	onUpdate: (id: string, content: string) => Promise<boolean>;
	onDelete: (id: string) => Promise<boolean>;
};

const acronymColumns = (
	onEdit: (a: Acronym) => void,
	onDelete: (a: Acronym) => void,
	/** Null until they are read, or when they cannot be. */
	enrichments: Map<string, SupplementEnrichment> | null,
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
		key: 'enriched',
		header: 'Enriched',
		nowrap: true,
		cell: (acronym) => (
			<SupplementLinks
				name={acronym.name}
				groups={enrichmentLinks(enrichments?.get(acronym.id))}
				digested={enrichments?.has(acronym.id)}
			/>
		),
	},
	{
		key: 'actions',
		header: <span className="sr-only">Actions</span>,
		width: 'w-px',
		nowrap: true,
		// Hugs its button: tighter side padding than the other columns.
		headerClassName: 'px-2!',
		className: 'px-2!',
		cell: (acronym) => (
			<div className="flex justify-end">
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
							theme={ButtonTheme.Icon}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={toggle}
						>
							<Icon name={IconName.DotsVertical} className="h-6 w-6" />
						</Button>
					)}
				/>
			</div>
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

	// Written by the semantic compile, not by this page, so read once. A
	// failed read leaves every row without links rather than failing the list.
	const queryClient = useQueryClient();
	const { data: enrichments } = useQuery({
		queryKey: ENRICHMENTS_QUERY_KEY,
		queryFn: async () => {
			const res = await supplementsApi.getEnrichments();
			if (res.error) throw new Error(res.message);
			return res;
		},
	});
	const enrichmentsById = useMemo(
		() =>
			enrichments == null ? null : new Map(enrichments.data.map((e) => [e.supplement_id, e])),
		[enrichments],
	);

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
		// An edited text's digests were emptied, so its old links are gone.
		await queryClient.invalidateQueries({ queryKey: ENRICHMENTS_QUERY_KEY });
	};

	const handleDelete = async () => {
		if (!confirmDelete) return;
		await acronymsApi.delete(confirmDelete.id);
		setConfirmDelete(null);
		await fetchAcronyms();
	};

	const hasAcronyms = acronyms.length > 0;

	return (
		<SettingsSection
			title="Supplements"
			hint="Define definitions for your account, department, or database context"
			action={
				<Button
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
					type="button"
					onClick={openAddModal}
					iconPosition="left"
				>
					<Icon name={IconName.ChatBubble} className="h-6 w-6" />
					Add
				</Button>
			}
		>
			{loading ? (
				<div role="status" aria-label="Loading supplements">
					<SkeletonTable columns={4} rows={5} />
				</div>
			) : hasAcronyms ? (
				<Table
					columns={acronymColumns(openEditModal, setConfirmDelete, enrichmentsById)}
					rows={acronyms}
					rowKey={(a) => a.id}
					layout="auto"
				/>
			) : (
				<EmptyState
					variant={EmptyStateVariant.Inline}
					title="No Supplements Created Yet"
					icon={IconName.ChatBubble}
					className={TABLE_CARD_CONTAINER_CLASSNAME}
				/>
			)}

			<ModalCreateNewItem
				open={modalOpen}
				onClose={handleClose}
				icon={IconName.ChatBubble}
				title={isEditing ? 'Edit Supplement' : 'Add Supplement'}
				submitLabel={isEditing ? 'Save' : 'Add'}
				onSubmit={handleSubmit}
				canSubmit={Boolean(canSubmit)}
				error={nameExists ? 'An acronym with this name already exists' : null}
			>
				<div>
					<label className="mb-1 block text-sm font-semibold text-body">Name</label>
					<TextInput
						type="text"
						value={name}
						onChange={(e) => setName(e.target.value)}
						placeholder="Name"
						error={nameExists}
					/>
					{checkingName && name.trim() && (
						<p className="mt-1 text-xs text-secondary">Checking name…</p>
					)}
				</div>
				<div>
					<label className="mb-1 block text-sm font-semibold text-body">
						Description
					</label>
					<Textarea
						value={description}
						onChange={(e) => setDescription(e.target.value)}
						placeholder="Add Short Description"
						rows={4}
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
		</SettingsSection>
	);
};

const CustomPromptsSection = ({
	title,
	subtitle,
	prompts,
	loading,
	onCreate,
	onUpdate,
	onDelete,
}: CustomPromptsSectionProps) => {
	const hasPrompts = prompts.length > 0;
	const [editing, setEditing] = useState(false);
	const [draft, setDraft] = useState('');
	const [saving, setSaving] = useState(false);
	const [saveError, setSaveError] = useState<string | null>(null);

	const handleButtonClick = () => {
		setSaveError(null);
		setDraft(hasPrompts ? prompts[0].content : '');
		setEditing(true);
	};

	const handleSave = async () => {
		// A second click while the request is in flight would repeat it (a
		// repeated delete fails: the prompt is already gone).
		if (saving) return;
		setSaving(true);
		setSaveError(null);
		try {
			const trimmed = draft.trim();
			let ok = true;
			if (hasPrompts) {
				ok = trimmed
					? await onUpdate(prompts[0].id, trimmed)
					: await onDelete(prompts[0].id);
			} else if (trimmed) {
				ok = await onCreate(trimmed);
			}
			// Stays open on a failed write, with the draft, so nothing typed is lost.
			if (ok) setEditing(false);
			else setSaveError('The prompt could not be saved. Try again.');
		} finally {
			setSaving(false);
		}
	};

	// Closing mid-write would let its completion close a reopened editor.
	const handleCancel = () => {
		if (saving) return;
		setEditing(false);
	};

	return (
		<>
			<SettingsSection
				title={title}
				hint={subtitle}
				action={
					editing ? (
						<div className="flex items-center gap-2">
							<Button
								theme={ButtonTheme.DangerOutline}
								type="button"
								disabled={saving}
								onClick={handleCancel}
							>
								Discard
							</Button>
							<Button
								theme={ButtonTheme.Primary}
								type="button"
								iconPosition="left"
								disabled={saving || (!hasPrompts && draft.trim() === '')}
								onClick={() => {
									void handleSave();
								}}
							>
								{saving ? (
									<Spinner aria-label="Saving" className="h-6 w-6" />
								) : (
									<Icon name={IconName.Save} className="h-6 w-6" aria-hidden />
								)}
								{saving ? 'Saving…' : 'Save'}
							</Button>
						</div>
					) : (
						<Button
							theme={ButtonTheme.Primary}
							size={Size.REGULAR}
							type="button"
							onClick={handleButtonClick}
							iconPosition="left"
						>
							<Icon name={IconName.Pencil} className="h-6 w-6" />
							{hasPrompts ? 'Edit' : 'Add'}
						</Button>
					)
				}
			>
				{editing ? (
					<div className="space-y-2">
						{/* The same dashed text-edit surface the description uses. */}
						<div className="settings-edit-field">
							<Textarea
								value={draft}
								onChange={(e) => {
									setDraft(e.target.value);
									setSaveError(null);
								}}
								placeholder="Enter Your Custom Prompt Prefix…"
								rows={Math.max(4, draft.split('\n').length)}
								readOnly={saving}
								aria-label="Prompt"
								autoFocus
							/>
						</div>
						{saveError ? (
							<p role="alert" className="text-sm text-error-text">
								{saveError}
							</p>
						) : null}
					</div>
				) : hasPrompts ? (
					<div className="space-y-3">
						<div className="rounded-lg border border-[var(--color-menu-divider)] bg-surface-default p-4">
							<p className="whitespace-pre-wrap wrap-anywhere text-sm text-body">
								{prompts[0].content}
							</p>
						</div>
					</div>
				) : loading ? (
					<div
						className={`space-y-3 p-4 ${TABLE_CARD_CONTAINER_CLASSNAME}`}
						role="status"
						aria-label="Loading custom prompts"
					>
						<SkeletonBlock className="h-3 w-20" />
						<SkeletonBlock
							variant={SkeletonVariant.RECTANGLE}
							className="h-24 w-full"
						/>
					</div>
				) : (
					<EmptyState
						variant={EmptyStateVariant.Inline}
						icon={IconName.ChatBubble}
						title="No Prompt"
						className={TABLE_CARD_CONTAINER_CLASSNAME}
					/>
				)}
			</SettingsSection>
		</>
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

	const handleCreate = async (content: string): Promise<boolean> => {
		try {
			const created = await promptsApi.create({ content });
			setPrompts((prev) => [created, ...prev]);
			return true;
		} catch {
			// The create may have committed with its response lost: reload, so a retry
			// edits that prompt instead of adding a second one.
			try {
				const adopted = promptsAfterFailedCreate(await promptsApi.get(), content);
				if (adopted) {
					setPrompts(adopted);
					return true;
				}
			} catch {
				// Keep the failure below.
			}
			return false;
		}
	};

	const handleUpdate = async (id: string, content: string): Promise<boolean> => {
		try {
			const updated = await promptsApi.update(id, { content });
			setPrompts((prev) => prev.map((p) => (p.id === id ? updated : p)));
			return true;
		} catch {
			return false;
		}
	};

	const handleDelete = async (id: string): Promise<boolean> => {
		try {
			const response = await promptsApi.delete(id);
			if (!response.ok) throw new Error('Delete failed');
			setPrompts((prev) => prev.filter((p) => p.id !== id));
			return true;
		} catch {
			return false;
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
				{ready ? (
					<StickyPageHeader contentClassName="max-w-[900px]">
						<div className="flex items-center gap-3">
							<Icon
								name={IconName.SemanticFabric}
								className="h-6 w-6 shrink-0 text-body"
							/>
							<Text as="h1" variant={TextVariant.PageTitle}>
								Semantic Input
							</Text>
						</div>
					</StickyPageHeader>
				) : null}
				<div className={`mx-auto w-full max-w-[900px] space-y-5 ${ready ? '' : 'hidden'}`}>
					<CustomPromptsSection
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
