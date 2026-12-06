// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Dropdown, TextInput } from '@/common/Input';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { useState } from 'react';
import { ModalCreateNewItem } from '@/common/modal/ModalCreateNewItem';
import { IconName } from '@/common/icons';
import { Role } from '@/enums/auth';
import type { UpdateUserInput, User } from '@/types/auth';

type EditUserModalProps = {
	user: User;
	roleLockedReason: string | null;
	submitting: boolean;
	error: string | null;
	onClose: () => void;
	onEdit: (input: UpdateUserInput) => void;
};

const ROLE_OPTIONS = [
	{ value: Role.Viewer, label: 'Viewer' },
	{ value: Role.Admin, label: 'Admin' },
];

export const EditUserModal = ({
	user,
	roleLockedReason,
	submitting,
	error,
	onClose,
	onEdit,
}: EditUserModalProps) => {
	const [name, setName] = useState(user.name);
	const [role, setRole] = useState<Role>(user.role);

	return (
		<ModalCreateNewItem
			open
			onClose={onClose}
			icon={IconName.User}
			title="Edit User"
			submitLabel={submitting ? 'Saving…' : 'Save'}
			canSubmit={!submitting && name.trim() !== ''}
			submitting={submitting}
			onSubmit={() => onEdit({ name: name.trim(), role })}
		>
			<Text as="p" variant={TextVariant.Caption}>
				{user.email}
			</Text>

			<label className="block space-y-1.5" htmlFor="edit-user-name">
				<span className="text-sm font-semibold text-heading">Name</span>
				<TextInput
					id="edit-user-name"
					type="text"
					required
					autoComplete="off"
					value={name}
					onChange={(event) => setName(event.target.value)}
				/>
			</label>

			<label className="block space-y-1.5" htmlFor="edit-user-role">
				<span className="text-sm font-semibold text-heading">Role</span>
				<Dropdown
					id="edit-user-role"
					value={role}
					disabled={roleLockedReason !== null}
					options={ROLE_OPTIONS}
					onChange={setRole}
				/>
			</label>

			{roleLockedReason ? <p className="text-xs text-secondary">{roleLockedReason}</p> : null}
			{error ? <p className="text-xs text-error-text">{error}</p> : null}
		</ModalCreateNewItem>
	);
};
