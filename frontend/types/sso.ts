// SPDX-FileCopyrightText: Copyright (c) 2026 Ishaan Harish
// SPDX-License-Identifier: Apache-2.0

import type { SsoProvider } from '@/api/auth';
import type { Role } from '@/enums/auth';

export type SsoGroupRoleConfig = {
	/** Claim that lists the user's groups, or a dotted path to a nested one. */
	claim: string;
	/** Scopes to request on top of the provider's own, e.g. `groups` for Okta. */
	extraScopes: string[];
	roleByGroup: ReadonlyMap<string, Role>;
	/** Role of a user in no mapped group. Null refuses the sign-in. */
	defaultRole: Role | null;
};

export type SsoGroupRoleDecision = {
	/** Null means the user may not sign in. */
	role: Role | null;
	/** The user's groups that are in the map, in the order the provider sent them. */
	matchedGroups: string[];
	/** Why no groups could be read, or null when the claim was there. */
	problem: string | null;
};

export type SsoConfigFormProps = {
	initialProviders: SsoProvider[];
	/** Set by the deployment, so shown but not edited here. Null when roles are assigned in the app. */
	groupRoles: {
		claim: string;
		/** Null refuses the sign-in of a user in none of the groups. */
		defaultRole: Role | null;
		roles: { group: string; role: Role }[];
	} | null;
};

export type UsersManagerProps = {
	/** Users whose role follows their SSO groups. */
	ssoRoleUserIds: string[];
};
