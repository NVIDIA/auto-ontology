// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Dropdown, TextInput, Textarea } from '@/common/Input';
import { InputsSearch } from '@/common/InputsSearch';
import { SortMenu } from '@/common/SortMenu';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import { MembersSelect } from '@/common/MembersSelect';
import { StickyPageHeader } from '@/common/StickyPageHeader';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import Image from 'next/image';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { groupsApi } from '@/api/groups';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { ConfirmModal, ModalCreateNewItem } from '@/common/modal';
import { PopoverMenu } from '@/common/PopoverMenu';
import { ProductSpinner } from '@/common/Spinner';
import { ColorPicker } from '@/components/settings/ColorPicker';
import { Size, ButtonTheme } from '@/enums/button';
import { Role } from '@/enums/auth';
import type { User } from '@/types/auth';
import type { Owner } from '@/types/owners';
import { MAX_GROUP_NAME_LENGTH, type Group } from '@/types/groups';
import { UserAvatar } from '@/common/UserAvatar';
import { initials } from '@/lib/initials';
import { invalidateOwners } from '@/lib/queries/owners';

const SORT_OPTIONS: SortMenuOption<'name'>[] = [{ key: 'name', label: 'Name' }];

const DEFAULT_GROUP_COLOR = '#6bacdb';

const labelClassName = 'mb-1 block text-sm font-semibold text-body';

type Draft = {
	id: string | null;
	name: string;
	description: string;
	color: string;
	/** `null` until a role is picked on a new group. */
	role: Role | null;
	userIds: string[];
};

const emptyDraft = (): Draft => ({
	id: null,
	name: '',
	description: '',
	color: DEFAULT_GROUP_COLOR,
	role: null,
	userIds: [],
});

const ROLE_OPTIONS = [
	{ value: Role.Viewer, label: 'Viewer' },
	{ value: Role.Admin, label: 'Admin' },
];

const asRole = (role: string): Role => (role === Role.Admin ? Role.Admin : Role.Viewer);

const messageOf = (result: { error?: boolean; message?: string }, fallback: string): string =>
	result.message || fallback;

/** Member avatars drawn in a group card's stack before the rest are left to the count. */
const MEMBER_STACK_LIMIT = 3;

// "Zone Card" in the design: Background/Default, a Grey 200 border, 12px corners and 20px padding.
const GroupCard = ({
	group,
	imageById,
	onEdit,
	onDelete,
}: {
	group: Group;
	/** Each account's photo, by id: a group's member list carries only names. */
	imageById: Map<string, string | null | undefined>;
	onEdit: (group: Group) => void;
	onDelete: (group: Group) => void;
}) => {
	const count = group.users.length;
	return (
		<li className="flex flex-col gap-4 rounded-xl border border-[var(--color-menu-divider)] bg-surface-default p-5">
			<div className="flex items-center gap-3.5">
				{/* The group's colour at 16%, the way the design tints its icon tile. */}
				<span
					aria-hidden
					className="flex size-11 shrink-0 items-center justify-center rounded-xl"
					style={{
						backgroundColor: `color-mix(in srgb, ${group.color} 16%, transparent)`,
						color: group.color,
					}}
				>
					<Icon name={IconName.Users} className="h-6 w-6" />
				</span>
				<div className="flex min-w-0 flex-1 flex-col">
					<div className="flex min-w-0 items-baseline gap-2">
						<h2 className="min-w-0 truncate text-base leading-6 font-semibold text-heading">
							{group.name}
						</h2>
						<span className="shrink-0 text-sm leading-5 text-secondary">
							{group.role === Role.Admin ? 'Admin' : 'Viewer'}
						</span>
					</div>
					<p className="truncate text-sm leading-5 text-secondary">
						{group.description?.trim() ? group.description : 'No description'}
					</p>
				</div>
				<PopoverMenu
					items={[
						{
							label: 'Edit',
							icon: <Icon name={IconName.Pencil} className="h-6 w-6" />,
							onClick: () => onEdit(group),
						},
						{
							label: 'Delete',
							icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
							onClick: () => onDelete(group),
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
							aria-label={`Actions for ${group.name}`}
						>
							<Icon name={IconName.DotsVertical} className="h-6 w-6" />
						</Button>
					)}
				/>
			</div>
			<div className="h-px w-full bg-[var(--color-menu-divider)]" />
			<div className="flex min-w-0 items-center gap-2 text-sm leading-5">
				{count > 0 ? (
					<span className="flex shrink-0 items-center">
						{group.users.slice(0, MEMBER_STACK_LIMIT).map((user, index) => (
							<span
								key={user.id}
								className={`rounded-full ring-2 ring-surface-default ${index > 0 ? '-ml-1' : ''}`}
							>
								<UserAvatar size="md" image={imageById.get(user.id)}>
									{initials(user.name || user.email)}
								</UserAvatar>
							</span>
						))}
					</span>
				) : null}
				<span className={`truncate ${count === 0 ? 'text-body' : 'text-secondary'}`}>
					{count === 0 ? 'No members' : `${count} ${count === 1 ? 'member' : 'members'}`}
				</span>
			</div>
		</li>
	);
};

type GroupsSectionProps = {
	/** Accounts already loaded for the users table, offered as members. */
	users: User[];
	/** True while that account list is still loading. Saving waits for it. */
	usersLoading: boolean;
	/** Bumped after an account is deleted so membership is read again. */
	refreshToken: number;
};

export const GroupsSection = ({ users, usersLoading, refreshToken }: GroupsSectionProps) => {
	const queryClient = useQueryClient();
	const [groups, setGroups] = useState<Group[]>([]);
	const [query, setQuery] = useState('');
	const [direction, setDirection] = useState<SortDirection>('asc');
	const [loading, setLoading] = useState(true);
	const [loadError, setLoadError] = useState<string | null>(null);
	const [draft, setDraft] = useState<Draft | null>(null);
	const [saving, setSaving] = useState(false);
	const [submitError, setSubmitError] = useState<string | null>(null);
	const [pendingDelete, setPendingDelete] = useState<Group | null>(null);
	const [deleting, setDeleting] = useState(false);
	const [deleteError, setDeleteError] = useState<string | null>(null);

	const load = useCallback(async (isCurrent: () => boolean = () => true) => {
		setLoading(true);
		const result = await groupsApi.getAll();
		if (!isCurrent()) return;
		if (result.error) {
			setLoadError(messageOf(result, 'Failed to load groups.'));
			setGroups([]);
		} else {
			setLoadError(null);
			setGroups(result.data ?? []);
		}
		setLoading(false);
	}, []);

	useEffect(() => {
		let cancelled = false;
		// `load` writes state only after the request resolves. The rule sees the
		// call itself, which returns a promise, as a synchronous setState.
		// eslint-disable-next-line react-hooks/set-state-in-effect -- awaited inside load
		void load(() => !cancelled);
		return () => {
			cancelled = true;
		};
	}, [load, refreshToken]);

	const sortedUsers = useMemo(
		() =>
			[...users].sort((left, right) =>
				(left.name || left.email).localeCompare(right.name || right.email),
			),
		[users],
	);

	// The accounts, shaped for the shared members picker.
	const imageById = useMemo(
		() => new Map(users.map((user) => [user.id, user.image] as const)),
		[users],
	);

	const memberOptions = useMemo<Owner[]>(
		() =>
			sortedUsers.map((user) => ({
				id: user.id,
				name: user.name || user.email,
				kind: 'user',
				color: null,
				image: user.image ?? null,
				permissions: [],
				member_ids: [],
			})),
		[sortedUsers],
	);

	const openCreate = () => {
		setSubmitError(null);
		setDraft(emptyDraft());
	};

	const openEdit = (group: Group) => {
		setSubmitError(null);
		setDraft({
			id: group.id,
			name: group.name,
			description: group.description,
			color: group.color,
			role: asRole(group.role),
			userIds: group.users.map((user) => user.id),
		});
	};

	const closeDraft = () => {
		if (saving) return;
		setDraft(null);
		setSubmitError(null);
	};

	const save = async () => {
		if (draft == null) return;
		const name = draft.name.trim();
		if (name === '') return;
		setSaving(true);
		setSubmitError(null);
		const known = new Set(users.map((user) => user.id));
		const existing =
			draft.id == null ? undefined : groups.find((group) => group.id === draft.id);
		// A deleted account stays on the group with an empty email. Drop only
		// those ids: the backend rejects them. Keep every other id, including
		// one the account list did not return, so a failed or partial user
		// load cannot clear the membership.
		const stillMembers = new Set(
			(existing?.users ?? [])
				.filter((member) => member.email !== '')
				.map((member) => member.id),
		);
		const input = {
			name,
			description: draft.description.trim() === '' ? null : draft.description.trim(),
			color: draft.color,
			role: draft.role ?? Role.Viewer,
			user_ids: draft.userIds.filter((id) => known.has(id) || stillMembers.has(id)),
		};
		const result =
			draft.id == null
				? await groupsApi.create(input)
				: await groupsApi.update(draft.id, input);
		setSaving(false);
		if (result.error || result.data == null) {
			setSubmitError(messageOf(result, 'Could not save the group.'));
			return;
		}
		setDraft(null);
		await load();
		await invalidateOwners(queryClient);
	};

	const confirmDelete = async () => {
		if (pendingDelete == null) return;
		setDeleting(true);
		setDeleteError(null);
		const result = await groupsApi.delete(pendingDelete.id);
		setDeleting(false);
		if (result.error) {
			setDeleteError(messageOf(result, 'Could not delete the group.'));
			return;
		}
		setPendingDelete(null);
		await load();
		await invalidateOwners(queryClient);
	};

	const needle = query.trim().toLowerCase();
	const visibleGroups = groups
		.filter(
			(group) =>
				needle === '' ||
				group.name.toLowerCase().includes(needle) ||
				group.description.toLowerCase().includes(needle),
		)
		.sort((left, right) => {
			const order = left.name.localeCompare(right.name);
			return direction === 'asc' ? order : -order;
		});

	const isEmpty = !loading && !loadError && groups.length === 0;

	const canSave =
		(draft?.name.trim() ?? '') !== '' && draft?.role != null && !saving && !usersLoading;

	return (
		<section className="flex flex-1 flex-col">
			{loadError ? (
				<p className="mb-3 text-xs text-error-text" role="alert">
					{loadError}
				</p>
			) : null}

			{loading ? (
				// Nothing of the page is shown until the list is known: the header and
				// table, or the empty state, would flash and then be swapped out.
				<div className="flex flex-1 items-center justify-center">
					<ProductSpinner aria-label="Loading groups" />
				</div>
			) : isEmpty ? (
				// Same layout and type as the Zones empty state.
				<div
					role="status"
					className="flex w-full flex-1 flex-col items-center justify-center gap-4 text-center"
				>
					<Image
						src="/empty-state/zones-light.svg"
						alt=""
						width={684}
						height={291}
						unoptimized
						className="block h-auto w-full max-w-[684px] dark:hidden"
					/>
					<Image
						src="/empty-state/zones-dark.svg"
						alt=""
						width={684}
						height={291}
						unoptimized
						className="hidden h-auto w-full max-w-[684px] dark:block"
					/>
					<p className="text-sm font-semibold text-body">No Groups Created Yet</p>
					<Button
						theme={ButtonTheme.Primary}
						size={Size.REGULAR}
						type="button"
						onClick={openCreate}
						iconPosition="left"
					>
						<Icon name={IconName.Users} className="h-6 w-6" />
						Create New Group
					</Button>
				</div>
			) : (
				<div className="flex flex-col gap-5">
					<StickyPageHeader className="-mb-5">
						<div className="flex flex-col gap-5">
							<div className="flex items-center gap-2">
								<Icon
									name={IconName.Users}
									className="h-6 w-6 shrink-0 text-body"
								/>
								<Text as="h1" variant={TextVariant.PageTitle}>
									Groups
								</Text>
							</div>
							<div className="flex items-center gap-2">
								<InputsSearch
									value={query}
									onChange={setQuery}
									placeholder="Search Groups…"
									aria-label="Search groups"
									className="min-w-0 flex-1"
								/>
								<SortMenu
									bordered
									options={SORT_OPTIONS}
									sortBy="name"
									direction={direction}
									onChange={(_sortBy, nextDirection) =>
										setDirection(nextDirection)
									}
								/>
								<Button
									theme={ButtonTheme.Primary}
									size={Size.REGULAR}
									type="button"
									onClick={openCreate}
									iconPosition="left"
								>
									<Icon name={IconName.Users} className="h-6 w-6" />
									Create New Group
								</Button>
							</div>
						</div>
					</StickyPageHeader>
					{visibleGroups.length === 0 ? (
						<p role="status" className="py-10 text-center text-sm text-secondary">
							No groups match.
						</p>
					) : (
						<ul className="flex flex-col gap-4">
							{visibleGroups.map((group) => (
								<GroupCard
									key={group.id}
									group={group}
									imageById={imageById}
									onEdit={openEdit}
									onDelete={(target) => {
										setDeleteError(null);
										setPendingDelete(target);
									}}
								/>
							))}
						</ul>
					)}
				</div>
			)}

			<ModalCreateNewItem
				open={draft != null}
				onClose={closeDraft}
				error={submitError}
				icon={IconName.Users}
				title={draft?.id == null ? 'Create Group' : 'Edit Group'}
				submitLabel={draft?.id == null ? 'Create' : 'Save'}
				canSubmit={canSave}
				onSubmit={save}
			>
				{draft ? (
					<>
						<div className="flex items-end gap-2">
							<div className="min-w-0 flex-1">
								<label htmlFor="group-name" className={labelClassName}>
									Name
								</label>
								<TextInput
									id="group-name"
									type="text"
									value={draft.name}
									maxLength={MAX_GROUP_NAME_LENGTH}
									onChange={(event) => {
										setDraft({ ...draft, name: event.target.value });
										setSubmitError(null);
									}}
									placeholder="Finance"
								/>
							</div>
							<div>
								<span className="sr-only">Color</span>
								<ColorPicker
									value={draft.color}
									onChange={(color) => setDraft({ ...draft, color })}
								/>
							</div>
						</div>
						<div>
							<label htmlFor="group-description" className={labelClassName}>
								Description
							</label>
							<Textarea
								id="group-description"
								value={draft.description}
								rows={2}
								onChange={(event) =>
									setDraft({ ...draft, description: event.target.value })
								}
							/>
						</div>
						<div className="flex items-end gap-4">
							<div className="min-w-0 flex-1">
								<label htmlFor="group-role" className={labelClassName}>
									Role
								</label>
								<Dropdown
									id="group-role"
									value={draft.role as Role}
									placeholder="Select Role"
									options={ROLE_OPTIONS}
									onChange={(next) => setDraft({ ...draft, role: next })}
								/>
							</div>
						</div>
						<div>
							<label htmlFor="group-members" className={labelClassName}>
								Members
							</label>
							{usersLoading ? (
								<p className="text-xs text-secondary">Loading users…</p>
							) : memberOptions.length === 0 ? (
								<p className="text-xs text-secondary">No users to add.</p>
							) : (
								<MembersSelect
									id="group-members"
									variant="field"
									options={memberOptions}
									value={draft.userIds}
									onChange={(userIds) => setDraft({ ...draft, userIds })}
								/>
							)}
						</div>
					</>
				) : null}
			</ModalCreateNewItem>

			<ConfirmModal
				open={pendingDelete != null}
				title="Delete Group"
				message={
					pendingDelete == null
						? ''
						: `Delete group "${pendingDelete.name}"? Members keep their accounts.`
				}
				onConfirm={confirmDelete}
				onCancel={() => {
					if (deleting) return;
					setPendingDelete(null);
					setDeleteError(null);
				}}
				confirming={deleting}
				error={deleteError}
			/>
		</section>
	);
};
