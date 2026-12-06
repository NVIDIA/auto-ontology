// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Dropdown, TextInput } from '@/common/Input';
import { useState } from 'react';
import { ModalCreateNewItem } from '@/common/modal/ModalCreateNewItem';
import { IconName } from '@/common/icons';
import { Role } from '@/enums/auth';

const ROLE_OPTIONS = [
	{ value: Role.Viewer, label: 'Viewer' },
	{ value: Role.Admin, label: 'Admin' },
];

export type InviteUserInput = {
	email: string;
	name: string;
	role: Role;
};

type InviteUserModalProps = {
	submitting: boolean;
	error: string | null;
	onClose: () => void;
	onInvite: (input: InviteUserInput) => void;
};

export const InviteUserModal = ({ submitting, error, onClose, onInvite }: InviteUserModalProps) => {
	const [email, setEmail] = useState('');
	const [role, setRole] = useState<Role>(Role.Viewer);

	return (
		<ModalCreateNewItem
			open
			onClose={onClose}
			icon={IconName.Envelope}
			title="Invite User"
			submitLabel={submitting ? 'Inviting…' : 'Invite'}
			canSubmit={!submitting && email.trim() !== ''}
			submitting={submitting}
			onSubmit={() => onInvite({ email, name: '', role })}
		>
			<p className="text-sm text-body">
				Create a one-time link for a specific user by email and send it yourself. The link
				expires in 2 days.
			</p>

			<label className="block space-y-1.5" htmlFor="invite-email">
				<span className="text-sm font-semibold text-heading">Email</span>
				<TextInput
					id="invite-email"
					type="email"
					required
					autoComplete="off"
					value={email}
					onChange={(event) => setEmail(event.target.value)}
				/>
			</label>

			<label className="block space-y-1.5" htmlFor="invite-role">
				<span className="text-sm font-semibold text-heading">Role</span>
				<Dropdown id="invite-role" value={role} options={ROLE_OPTIONS} onChange={setRole} />
			</label>

			{error ? <p className="text-xs text-error-text">{error}</p> : null}
		</ModalCreateNewItem>
	);
};
