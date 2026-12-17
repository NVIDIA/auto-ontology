// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { requireAdmin } from '@/auth/auth-guards';
import { ThemesView } from './ThemesView';

const AdminThemesPage = async () => {
	await requireAdmin();
	return <ThemesView />;
};

export default AdminThemesPage;
