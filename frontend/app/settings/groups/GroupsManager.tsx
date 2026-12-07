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
		<div className="flex h-full flex-col overflow-auto p-10">
			<div className="mx-auto flex w-full max-w-[900px] flex-1 flex-col">
				<GroupsSection users={users} usersLoading={usersLoading} refreshToken={0} />
			</div>
		</div>
	);
};
