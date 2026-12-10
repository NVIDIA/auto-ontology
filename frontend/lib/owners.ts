// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CSSProperties } from 'react';
import { userCan, type PermissionRequest } from '@/auth/permissions';
import type { ResolvedUser } from '@/auth/resolve-user';
import { Role } from '@/enums/auth';
import { ComposerSectionKind } from '@/enums/datasources';
import type { ComposerOwnerSection } from '@/types/composer-section';
import type { Owner } from '@/types/owners';

/** Section id a save reads the chosen owner from. It is the column name. */
export const OWNER_SECTION_ID = 'owner_id';

// A group's color is one of the design system's Color Picker swatches. Classes are written out in
// full so Tailwind can see them; the six older stored values map to the nearest swatch.
const GROUP_COLOR_CLASS: Record<string, string> = {
	'#fec929': 'bg-[#fec929]',
	'#a6c94d': 'bg-[#a6c94d]',
	'#82cbf2': 'bg-[#82cbf2]',
	'#d8b3d5': 'bg-[#d8b3d5]',
	'#eab6cc': 'bg-[#eab6cc]',
	'#f1aa26': 'bg-[#f1aa26]',
	'#88b04e': 'bg-[#88b04e]',
	'#6bacdb': 'bg-[#6bacdb]',
	'#ba8fb9': 'bg-[#ba8fb9]',
	'#e199b7': 'bg-[#e199b7]',
	'#e58923': 'bg-[#e58923]',
	'#6b994d': 'bg-[#6b994d]',
	'#558fc4': 'bg-[#558fc4]',
	'#9d6e9e': 'bg-[#9d6e9e]',
	'#d87ca2': 'bg-[#d87ca2]',
	'#da6721': 'bg-[#da6721]',
	'#4e854b': 'bg-[#4e854b]',
	'#4473ad': 'bg-[#4473ad]',
	'#825187': 'bg-[#825187]',
	'#cf5d8e': 'bg-[#cf5d8e]',
	'#cf441e': 'bg-[#cf441e]',
	'#337247': 'bg-[#337247]',
	'#375898': 'bg-[#375898]',
	'#673773': 'bg-[#673773]',
	'#c73b7b': 'bg-[#c73b7b]',
	'#c61d1b': 'bg-[#c61d1b]',
	'#126043': 'bg-[#126043]',
	'#2d4084': 'bg-[#2d4084]',
	'#502564': 'bg-[#502564]',
	'#bf0e6c': 'bg-[#bf0e6c]',
	'#0ea5e9': 'bg-[#6bacdb]',
	'#8b5cf6': 'bg-[#9d6e9e]',
	'#ec4899': 'bg-[#d87ca2]',
	'#f97316': 'bg-[#e58923]',
	'#14b8a6': 'bg-[#6b994d]',
	'#eab308': 'bg-[#fec929]',
};

/** Tailwind background for a group's stored hex, or a neutral swatch. */
export const groupColorClass = (color: string | null | undefined): string =>
	(color != null && GROUP_COLOR_CLASS[color]) || 'bg-divider-strong';

/** The Groups page's avatar: the group's colour as a 16% tint behind a glyph in the full colour. */
export const groupAvatarStyle = (color: string | null | undefined): CSSProperties => {
	const base = color ?? 'var(--color-divider-strong)';
	return {
		backgroundColor: `color-mix(in srgb, ${base} 16%, transparent)`,
		color: base,
	};
};

export const filterOwnersByPermission = (owners: Owner[], permission: string): Owner[] =>
	owners.filter((owner) => owner.permissions.includes(permission));

export const findOwner = (
	owners: Owner[],
	ownerId: string | null | undefined,
): Owner | undefined => (ownerId ? owners.find((owner) => owner.id === ownerId) : undefined);

/** Eligible owners, with the current one kept even when they no longer qualify. */
export const ownerChoices = (
	owners: Owner[],
	permission: string,
	currentId?: string | null,
): Owner[] => {
	const eligible = filterOwnersByPermission(owners, permission);
	const current = findOwner(owners, currentId);
	if (current != null && !eligible.some((owner) => owner.id === current.id)) {
		return [current, ...eligible];
	}
	return eligible;
};

/** The signed-in account, when that account is allowed to own this kind of object. */
export const defaultOwnerId = (
	owners: Owner[],
	permission: string,
	userId: string | null | undefined,
): string =>
	userId != null &&
	filterOwnersByPermission(owners, permission).some((owner) => owner.id === userId)
		? userId
		: '';

/**
 * The owner a save should write.
 *
 * Undefined when the field was not edited. Null clears the owner. A string
 * assigns that user or group.
 */
export const changedOwnerId = (
	edit: unknown,
	current: string | null | undefined,
): string | null | undefined => {
	if (typeof edit !== 'string') return undefined;
	const next = edit.trim();
	if (next === (current ?? '')) return undefined;
	return next === '' ? null : next;
};

const ownerGrants = (owner: Owner, permission: PermissionRequest): boolean => {
	const requested = Object.entries(permission as Record<string, readonly string[]>).flatMap(
		([resource, actions]) => actions.map((action) => `${resource}:${action}`),
	);
	return requested.every((item) => owner.permissions.includes(item));
};

/**
 * Whether this account may edit through its own role or the entity's owner
 * group. Group permissions apply only when that exact group owns the entity.
 * Until the account is known this answers yes, so Edit does not flash off
 * before the session arrives. The write is checked again on the server.
 */
export const canEditEntity = ({
	user,
	permission,
	ownerId,
	owners = [],
}: {
	user: ResolvedUser | null;
	permission: PermissionRequest;
	ownerId?: string | null;
	owners?: Owner[];
}): boolean => {
	if (user == null) return true;
	if (user.role === Role.Admin) return true;
	if (userCan(user, permission)) return true;

	const owner = findOwner(owners, ownerId);
	return (
		owner?.kind === 'group' &&
		owner.member_ids.includes(user.id) &&
		ownerGrants(owner, permission)
	);
};

/** The owner card a detail page puts next to the object's other fields. */
export const entityOwnerSection = (
	ownerId: string | null | undefined,
	owners: Owner[],
	permission: string,
	editable = true,
	title = 'Owner',
): ComposerOwnerSection => ({
	type: ComposerSectionKind.OWNER,
	id: OWNER_SECTION_ID,
	title,
	ownerId: ownerId ?? null,
	permission,
	options: (editable ? ownerChoices(owners, permission, ownerId) : owners).map((owner) => ({
		id: owner.id,
		name: owner.name,
		kind: owner.kind,
		color: owner.color,
		image: owner.image,
	})),
	editable,
});
