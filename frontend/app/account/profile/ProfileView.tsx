// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import { authClient, useSession } from '@/auth/auth-client';
import { groupsApi } from '@/api/groups';
import { Button } from '@/common/Button';
import { formatDate } from '@/common/date';
import { EmptyState } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { DatePicker, TextInput } from '@/common/Input';
import { SkeletonBlock } from '@/common/Skeleton';
import { SkeletonVariant } from '@/enums/skeleton';
import { TABLE_CARD_CONTAINER_CLASSNAME } from '@/common/Table';
import { Text } from '@/common/Text';
import { UserAvatar } from '@/common/UserAvatar';
import { useScrolled } from '@/hooks/useScrolled';
import { Toast } from '@/common/Toast';
import { SettingsRow } from '@/components/settings/SettingsRow';
import { SettingsSection } from '@/components/settings/SettingsSection';
import { ButtonTheme, Size } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { TextVariant } from '@/enums/text';
import { ToastVariant } from '@/enums/toast';
import { Role } from '@/enums/auth';
import type { Group } from '@/types/groups';
import { MAX_PHOTO_BYTES, photoToDataUrl } from './profile-photo';
import { initials } from '@/lib/initials';

const TOAST_MS = 4000;

type Notice = { message: string; variant: ToastVariant };

const roleLabel = (role: string | null | undefined): string =>
	(role ?? 'viewer')
		.split(',')
		.map((name) => name.trim())
		.filter(Boolean)
		.map((name) => name.charAt(0).toUpperCase() + name.slice(1))
		.join(', ');

const Avatar = ({ name, image }: { name: string; image: string | null }) => (
	<UserAvatar size="xxl" image={image}>
		{initials(name)}
	</UserAvatar>
);

type ProfileUser = NonNullable<ReturnType<typeof useSession>['data']>['user'];

/** The page while the session loads: the sticky title, then the Personal Details card with its photo and fields. */
const ProfileSkeleton = () => (
	<main
		role="status"
		aria-label="Loading profile"
		className="flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system"
	>
		<div className="shrink-0 border-b border-transparent px-10 pt-10 pb-5">
			<div className="mx-auto flex w-full max-w-[900px] items-center gap-3">
				<SkeletonBlock
					onPage
					variant={SkeletonVariant.CIRCLE}
					className="h-6 w-6 shrink-0"
				/>
				<SkeletonBlock onPage className="h-6 w-32" />
			</div>
		</div>
		<div aria-hidden className="px-10 pt-5 pb-10">
			<div className="mx-auto w-full max-w-[900px] space-y-5">
				{[0, 1].map((card) => (
					<div
						key={card}
						className="rounded-lg border border-divider bg-surface-default p-5"
					>
						<div className="mb-5 flex items-center justify-between gap-3">
							<div className="space-y-2">
								<SkeletonBlock className="h-5 w-40" />
								<SkeletonBlock className="h-3.5 w-72 max-w-full" />
							</div>
							<SkeletonBlock
								variant={SkeletonVariant.RECTANGLE}
								className="h-9 w-20 shrink-0"
							/>
						</div>
						<div className="flex items-center gap-4">
							<SkeletonBlock
								variant={SkeletonVariant.CIRCLE}
								className="h-16 w-16 shrink-0"
							/>
							<div className="flex-1 space-y-2">
								<SkeletonBlock className="h-4 w-1/3" />
								<SkeletonBlock className="h-3.5 w-1/4" />
							</div>
						</div>
					</div>
				))}
			</div>
		</div>
	</main>
);

const ProfileForm = ({
	user,
	onNotice,
}: {
	user: ProfileUser;
	onNotice: (notice: Notice) => void;
}) => {
	const [name, setName] = useState(user.name);
	const [birthday, setBirthday] = useState(user.birthday ?? '');
	const [image, setImage] = useState<string | null>(user.image ?? null);
	const [editing, setEditing] = useState(false);
	const [saving, setSaving] = useState(false);
	const [groups, setGroups] = useState<Group[] | null>(null);
	const fileRef = useRef<HTMLInputElement>(null);

	const userId = user.id;

	// Listing groups is admin-only, so other users get no My Groups section.
	const canSeeGroups = user.role === Role.Admin;

	useEffect(() => {
		if (!canSeeGroups) return;
		let cancelled = false;
		void groupsApi.getAll().then((result) => {
			if (cancelled) return;
			const all = result.error ? [] : (result.data ?? []);
			setGroups(all.filter((group) => group.users.some((member) => member.id === userId)));
		});
		return () => {
			cancelled = true;
		};
	}, [userId, canSeeGroups]);

	const trimmedName = name.trim();
	const dirty =
		trimmedName !== user.name ||
		birthday !== (user.birthday ?? '') ||
		image !== (user.image ?? null);
	const canSave = dirty && trimmedName !== '' && !saving;

	const handlePhoto = async (event: ChangeEvent<HTMLInputElement>) => {
		const file = event.target.files?.[0];
		event.target.value = '';
		if (file == null) return;
		if (!file.type.startsWith('image/')) {
			onNotice({ message: 'Choose an image file.', variant: ToastVariant.Error });
			return;
		}
		if (file.size > MAX_PHOTO_BYTES) {
			onNotice({
				message: 'The photo must be 5 MB or smaller.',
				variant: ToastVariant.Error,
			});
			return;
		}
		try {
			setImage(await photoToDataUrl(file));
		} catch {
			onNotice({ message: 'That image could not be read.', variant: ToastVariant.Error });
		}
	};

	const handleCancel = () => {
		setName(user.name);
		setBirthday(user.birthday ?? '');
		setImage(user.image ?? null);
		setEditing(false);
	};

	const handleSave = async () => {
		setSaving(true);
		const result = await authClient.updateUser({
			name: trimmedName,
			image: image ?? null,
			birthday,
		});
		setSaving(false);
		if (!result.error) setEditing(false);
		onNotice(
			result.error
				? {
						message: result.error.message ?? 'Failed to save your profile.',
						variant: ToastVariant.Error,
					}
				: { message: 'Profile saved', variant: ToastVariant.Success },
		);
	};

	const [headerRef, scrolled] = useScrolled<HTMLDivElement>();

	return (
		<main className="flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system">
			{/* The title stays put while the page scrolls beneath it, like the other pages'. */}
			<div
				ref={headerRef}
				className={`sticky top-0 z-10 shrink-0 border-b bg-surface-system px-10 pt-10 pb-5 ${scrolled ? 'border-divider' : 'border-transparent'}`}
			>
				<div className="mx-auto flex w-full max-w-[900px] items-center gap-3">
					<Icon name={IconName.UserRole} className="h-6 w-6 shrink-0 text-body" />
					<Text as="h1" variant={TextVariant.PageTitle}>
						My Profile
					</Text>
				</div>
			</div>
			<div className="px-10 pt-5 pb-10">
				<div className="mx-auto w-full max-w-[900px] space-y-5">
					<SettingsSection
						title="Personal Details"
						hint="Your photo and name are shown across the app. Your email and role are managed by an administrator."
						bodyClassName="flex flex-col gap-5"
						action={
							editing ? (
								<div className="flex items-center gap-2">
									<Button
										theme={ButtonTheme.Outline}
										size={Size.REGULAR}
										type="button"
										disabled={saving}
										onClick={handleCancel}
									>
										Cancel
									</Button>
									<Button
										theme={ButtonTheme.Primary}
										size={Size.REGULAR}
										type="button"
										disabled={!canSave}
										loading={saving}
										iconPosition="left"
										onClick={() => {
											void handleSave();
										}}
									>
										<Icon name={IconName.Save} className="h-6 w-6" />
										Save Changes
									</Button>
								</div>
							) : (
								<Button
									theme={ButtonTheme.Primary}
									size={Size.REGULAR}
									type="button"
									iconPosition="left"
									onClick={() => setEditing(true)}
								>
									<Icon name={IconName.Edit} className="h-6 w-6" />
									Edit
								</Button>
							)
						}
					>
						<div className="flex items-center gap-4">
							{editing ? (
								<button
									type="button"
									onClick={() => fileRef.current?.click()}
									aria-label="Change Photo"
									title="Change Photo"
									className="group relative shrink-0 cursor-pointer rounded-full"
								>
									<Avatar name={trimmedName || user.name} image={image} />
									<span className="absolute inset-0 flex items-center justify-center rounded-full bg-overlay-popup opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
										<Icon
											name={IconName.Pencil}
											className="h-6 w-6 text-light"
											aria-hidden
										/>
									</span>
								</button>
							) : (
								<Avatar name={trimmedName || user.name} image={image} />
							)}
							{editing ? (
								<div className="flex flex-col items-start justify-center gap-2">
									<div className="flex items-center gap-2">
										<Button
											theme={ButtonTheme.Outline}
											size={Size.REGULAR}
											type="button"
											iconPosition="left"
											onClick={() => fileRef.current?.click()}
										>
											<Icon name={IconName.Edit} className="h-6 w-6" />
											{image ? 'Change Photo' : 'Add Photo'}
										</Button>
										{image ? (
											<Button
												theme={ButtonTheme.Outline}
												size={Size.REGULAR}
												type="button"
												onClick={() => setImage(null)}
											>
												Remove
											</Button>
										) : null}
									</div>
									<Text
										as="p"
										variant={TextVariant.Note}
										text="JPG, PNG or GIF, up to 5 MB"
									/>
								</div>
							) : null}
							<input
								ref={fileRef}
								type="file"
								accept="image/*"
								className="hidden"
								onChange={(event) => {
									void handlePhoto(event);
								}}
							/>
						</div>

						{editing ? (
							<div className="flex flex-col gap-3">
								<SettingsRow
									title="Name"
									icon={IconName.User}
									htmlFor="profile-name"
									editable
								>
									<TextInput
										id="profile-name"
										value={name}
										onChange={(event) => setName(event.target.value)}
										error={trimmedName === ''}
										autoComplete="name"
									/>
								</SettingsRow>
								<SettingsRow
									title="Birthday"
									icon={IconName.Birthday}
									htmlFor="profile-birthday"
									editable
								>
									<DatePicker
										id="profile-birthday"
										value={birthday}
										max={new Date().toISOString().slice(0, 10)}
										onChange={setBirthday}
									/>
								</SettingsRow>
								<SettingsRow
									title="Email Address"
									icon={IconName.Envelope}
									htmlFor="profile-email"
								>
									<TextInput
										id="profile-email"
										value={user.email}
										disabled
										readOnly
									/>
								</SettingsRow>
								<SettingsRow
									title="Role"
									icon={IconName.UserRole}
									htmlFor="profile-role"
								>
									<TextInput
										id="profile-role"
										value={roleLabel(user.role)}
										disabled
										readOnly
									/>
								</SettingsRow>
							</div>
						) : (
							<div className="flex flex-col gap-3">
								<SettingsRow
									title="Name"
									icon={IconName.User}
									description={user.name}
								/>
								<SettingsRow
									title="Birthday"
									icon={IconName.Birthday}
									description={
										user.birthday
											? formatDate(user.birthday, 'MMMM D, YYYY')
											: ''
									}
								/>
								<SettingsRow
									title="Email Address"
									icon={IconName.Envelope}
									description={user.email}
								/>
								<SettingsRow
									title="Role"
									icon={IconName.UserRole}
									description={roleLabel(user.role)}
								/>
							</div>
						)}
					</SettingsSection>

					{canSeeGroups ? (
						<SettingsSection
							title="My Groups"
							hint="The groups you are a member of. Your access comes from their roles."
							bodyClassName="flex flex-col gap-3"
						>
							{groups == null ? (
								<div
									role="status"
									aria-label="Loading groups"
									className="flex flex-col gap-3"
								>
									{[0, 1, 2].map((row) => (
										<div
											key={row}
											aria-hidden
											className="flex items-center gap-3"
										>
											<SkeletonBlock
												variant={SkeletonVariant.CIRCLE}
												className="size-3 shrink-0"
											/>
											<div className="flex-1 space-y-2">
												<SkeletonBlock className="h-4 w-1/4" />
												<SkeletonBlock className="h-3.5 w-1/2" />
											</div>
										</div>
									))}
								</div>
							) : groups.length === 0 ? (
								<EmptyState
									variant={EmptyStateVariant.Inline}
									title="Not A Member Of Any Group Yet"
									icon={IconName.Users}
									className={`w-full ${TABLE_CARD_CONTAINER_CLASSNAME}`}
								/>
							) : (
								groups.map((group) => (
									<SettingsRow
										key={group.id}
										title={group.name}
										description={
											group.description || `Role: ${roleLabel(group.role)}`
										}
										leading={
											<span
												aria-hidden="true"
												className="size-3 shrink-0 rounded-full"
												style={{ backgroundColor: group.color }}
											/>
										}
									/>
								))
							)}
						</SettingsSection>
					) : null}
				</div>
			</div>
		</main>
	);
};

export const ProfileView = () => {
	const { data: session } = useSession();
	const [notice, setNotice] = useState<Notice | null>(null);

	// The toast dismisses itself; a newer one restarts the timer. It lives here
	// because the form below starts over when a save refreshes the account.
	useEffect(() => {
		if (notice == null) return;
		const timer = window.setTimeout(() => setNotice(null), TOAST_MS);
		return () => window.clearTimeout(timer);
	}, [notice]);

	const user = session?.user;
	if (user == null) {
		return <ProfileSkeleton />;
	}
	// Keyed by what is stored, so the form starts over from the account after a save.
	return (
		<>
			<ProfileForm
				key={`${user.id}:${user.name}:${user.birthday ?? ''}:${user.image?.length ?? 0}`}
				user={user}
				onNotice={setNotice}
			/>
			<Toast
				open={notice !== null}
				message={notice?.message ?? ''}
				title=""
				variant={notice?.variant}
				onClose={() => setNotice(null)}
			/>
		</>
	);
};
