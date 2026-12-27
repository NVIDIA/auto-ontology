// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { requireAdmin } from '@/auth/auth-guards';
import { getSsoGroupRoleConfig } from '@/auth/sso-group-sync';
import { getPrisma } from '@/lib/prisma';
import { SsoConfigForm } from './SsoConfigForm';

const clientIdOf = (oidcConfig: string | null): string | undefined => {
	if (!oidcConfig) return undefined;
	try {
		const { clientId } = JSON.parse(oidcConfig) as { clientId?: unknown };
		return typeof clientId === 'string' ? clientId : undefined;
	} catch {
		return undefined;
	}
};

const AdminSsoPage = async () => {
	await requireAdmin();
	// Fetch on the server so the form renders with the correct state on first
	// paint (no flash of the empty registration form before the client fetch).
	const rows = await getPrisma().ssoProvider.findMany({
		select: { providerId: true, issuer: true, domain: true, oidcConfig: true },
	});
	// Mapped to the `SsoProvider` shape `GET /api/sso-providers` returns, so the
	// form reads the same field names whether it renders from this server fetch
	// or from a later client refresh.
	// The client ID is an identifier, not a secret, so the admin page can show it
	// and pre-fill the edit form. The client secret is never read.
	const providers = rows.map(({ providerId, issuer, domain, oidcConfig }) => ({
		provider_id: providerId,
		issuer,
		domain,
		client_id: clientIdOf(oidcConfig),
	}));
	const config = getSsoGroupRoleConfig();
	const groupRoles = config && {
		claim: config.claim,
		defaultRole: config.defaultRole,
		roles: [...config.roleByGroup].map(([group, role]) => ({ group, role })),
	};
	return <SsoConfigForm initialProviders={providers} groupRoles={groupRoles} />;
};

export default AdminSsoPage;
