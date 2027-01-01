// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import { usersApi } from '@/api/users';
import type { User } from '@/types/auth';
import { GroupsSection } from './GroupsSection';

export const GroupsManager = () => {
	const [users, setUsers] = useState<User[]>([]);
	const [usersLoading, setUsersLoading] = useState(true);

	useEffect(() => {
		void usersApi.list().then((listed) => {
			setUsers(listed.users);
			setUsersLoading(false);
		});
	}, []);

	return (
		<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system p-10">
			<div className="flex w-full flex-1 flex-col">
				<GroupsSection users={users} usersLoading={usersLoading} refreshToken={0} />
			</div>
		</main>
	);
};
