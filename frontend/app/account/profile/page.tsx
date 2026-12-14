// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { requireUser } from '@/auth/auth-guards';
import { ProfileView } from './ProfileView';

const ProfilePage = async () => {
	await requireUser();
	return <ProfileView />;
};

export default ProfilePage;
