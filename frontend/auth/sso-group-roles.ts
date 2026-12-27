// SPDX-FileCopyrightText: Copyright (c) 2026 Ishaan Harish
// SPDX-License-Identifier: Apache-2.0

// Which role a user gets from the groups their identity provider reports. This
// module only reads the configuration and decides; auth/sso-group-sync.ts
// applies the decision at sign-in.

import { Role } from '../enums/auth';

const GROUP_ROLES = 'AUTO_ONTOLOGY_SSO_GROUP_ROLES';
const GROUPS_CLAIM = 'AUTO_ONTOLOGY_SSO_GROUPS_CLAIM';
const DEFAULT_ROLE = 'AUTO_ONTOLOGY_SSO_DEFAULT_ROLE';
const EXTRA_SCOPES = 'AUTO_ONTOLOGY_SSO_EXTRA_SCOPES';

/** The value of AUTO_ONTOLOGY_SSO_DEFAULT_ROLE that refuses the sign-in. */
const DENY = 'deny';

/** Highest first: a user in several mapped groups gets the first of their roles. */
const PRECEDENCE: readonly Role[] = [Role.Admin, Role.Viewer];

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

type Claims = Readonly<Record<string, unknown>>;

const isRecord = (value: unknown): value is Record<string, unknown> =>
	typeof value === 'object' && value !== null && !Array.isArray(value);

const isRole = (value: unknown): value is Role => PRECEDENCE.some((role) => role === value);

const highestRole = (roles: readonly Role[]): Role | undefined =>
	PRECEDENCE.find((role) => roles.includes(role));

const parseGroupRoles = (raw: string): Map<string, Role> => {
	let parsed: unknown;
	try {
		parsed = JSON.parse(raw);
	} catch {
		parsed = null;
	}
	if (!isRecord(parsed) || Object.keys(parsed).length === 0) {
		throw new Error(
			`${GROUP_ROLES} must be a JSON object that maps at least one group to a role, ` +
				`such as {"ontology-admins": "admin"}.`,
		);
	}

	const roleByGroup = new Map<string, Role>();
	const problems: string[] = [];
	for (const [group, value] of Object.entries(parsed)) {
		const roles: unknown[] = Array.isArray(value) ? value : [value];
		const unknown = roles.filter((role) => !isRole(role));
		const role = highestRole(roles.filter(isRole));
		if (unknown.length > 0 || !role) {
			const named = unknown.map((name) => JSON.stringify(name)).join(', ') || 'no role';
			problems.push(`${JSON.stringify(group)} has ${named}`);
		} else {
			roleByGroup.set(group, role);
		}
	}
	if (problems.length > 0) {
		throw new Error(
			`${GROUP_ROLES}: ${problems.join('; ')}. The roles are ${PRECEDENCE.join(' and ')}.`,
		);
	}
	return roleByGroup;
};

/**
 * Read the group-to-role settings, or null when no group map is set. Throws on
 * a value that can't be honoured, because ignoring one would grant or refuse
 * access against the administrator's intent.
 */
export const readSsoGroupRoleConfig = (
	env: Readonly<Record<string, string | undefined>>,
): SsoGroupRoleConfig | null => {
	const groupRoles = env[GROUP_ROLES]?.trim();
	const defaultRole = env[DEFAULT_ROLE]?.trim();
	if (!groupRoles) {
		if (defaultRole) throw new Error(`${DEFAULT_ROLE} needs ${GROUP_ROLES} to be set too.`);
		return null;
	}

	const roleByGroup = parseGroupRoles(groupRoles);
	if (defaultRole && defaultRole !== DENY && !isRole(defaultRole)) {
		throw new Error(
			`${DEFAULT_ROLE} is ${JSON.stringify(defaultRole)}, but must be ` +
				`${[...PRECEDENCE, DENY].join(', ')}, or empty for ${Role.Viewer}.`,
		);
	}
	return {
		claim: env[GROUPS_CLAIM]?.trim() || 'groups',
		extraScopes: env[EXTRA_SCOPES]?.split(/[\s,]+/).filter(Boolean) ?? [],
		roleByGroup,
		defaultRole: defaultRole === DENY ? null : isRole(defaultRole) ? defaultRole : Role.Viewer,
	};
};

/**
 * A claim by its exact name, which may itself contain dots (Auth0 names custom
 * claims with a URL), or else by a dotted path such as `realm_access.roles`.
 */
const readClaim = (claims: Claims, name: string): unknown => {
	if (Object.hasOwn(claims, name)) return claims[name];
	return name
		.split('.')
		.reduce<unknown>(
			(value, key) => (isRecord(value) && Object.hasOwn(value, key) ? value[key] : undefined),
			claims,
		);
};

const groupNames = (value: unknown): string[] =>
	(Array.isArray(value) ? value : [value]).filter(
		(group): group is string => typeof group === 'string',
	);

/** Entra ID leaves out a long group list and points to an API instead. */
const isGroupOverage = (claims: Claims, name: string): boolean =>
	claims.hasgroups === true ||
	(isRecord(claims._claim_names) && Object.hasOwn(claims._claim_names, name));

/**
 * Decide a user's role from the first of `sources` that has the groups claim.
 * The caller passes only claims it has verified, the most trusted first.
 */
export const decideSsoGroupRole = (
	config: SsoGroupRoleConfig,
	sources: readonly Claims[],
): SsoGroupRoleDecision => {
	const value = sources
		.map((claims) => readClaim(claims, config.claim))
		.find((claim) => claim !== undefined && claim !== null);
	const matchedGroups = groupNames(value).filter((group) => config.roleByGroup.has(group));
	const role = highestRole(matchedGroups.flatMap((group) => config.roleByGroup.get(group) ?? []));

	let problem: string | null = null;
	if (value === undefined || value === null) {
		problem = sources.some((claims) => isGroupOverage(claims, config.claim))
			? `the provider left out the "${config.claim}" claim because the user is in too many groups`
			: `the provider sent no "${config.claim}" claim`;
	}
	return { role: role ?? config.defaultRole, matchedGroups, problem };
};
