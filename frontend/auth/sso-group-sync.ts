// SPDX-FileCopyrightText: Copyright (c) 2026 Ishaan Harish
// SPDX-License-Identifier: Apache-2.0

// Give each user the role their identity provider's groups map to, at every SSO
// sign-in. Off unless AUTO_ONTOLOGY_SSO_GROUP_ROLES is set.
//
// Better Auth calls `resolveUser` with claims it has already verified (for an ID
// token: signature, issuer, and audience) and before it writes anything, so a
// refused user gets no account and no session. `provisionUser` runs once the
// account exists but before the browser gets its session cookie, so nobody acts
// with the role of an earlier sign-in. `revokeRefusedUser` is an after hook.

import { defineRequestState } from '@better-auth/core/context';
import type { SSOOptions } from '@better-auth/sso';
import { getPrisma } from '@/lib/prisma';
import { isExactAdmin, removesLastExactAdmin } from '@/auth/exact-admin';
import { decideSsoGroupRole, readSsoGroupRoleConfig } from '@/auth/sso-group-roles';
import { Role } from '@/enums/auth';
import { SSO_DENIED_ERROR } from '@/constants/sso';
import type { SsoGroupRoleConfig, SsoGroupRoleDecision } from '@/types/sso';

/** Better Auth's providerId for local email+password accounts (never an SSO link). */
const CREDENTIAL_PROVIDER = 'credential';

type RoleHolder = { id: string; email: string; role?: string | null };

/** The group-to-role settings, or null when roles are assigned in the app. */
export const getSsoGroupRoleConfig = (): SsoGroupRoleConfig | null =>
	readSsoGroupRoleConfig(process.env);

/**
 * The account `seedAdmin` maintains. Its role never follows the groups, so a
 * wrong map can always be repaired by signing in with its password.
 */
const isBootstrapAdmin = (email: string): boolean =>
	Boolean(process.env.AUTO_ONTOLOGY_ADMIN_PASSWORD) &&
	email.toLowerCase() === process.env.AUTO_ONTOLOGY_ADMIN_EMAIL?.trim().toLowerCase();

/** The decision for the sign-in in progress, from `resolveUser` to `provisionUser`. */
const signInDecision = defineRequestState<SsoGroupRoleDecision | null>(() => null);

/** An existing user whose sign-in was refused, until `revokeRefusedUser` has run. */
const refusedUser = defineRequestState<RoleHolder | null>(() => null);

/**
 * Store the decided role and log the change. A null role takes every permission
 * away: API and MCP tokens act with the stored role, so they stop working too.
 * The last admin keeps the role.
 */
const applyRole = async (user: RoleHolder, decision: SsoGroupRoleDecision): Promise<void> => {
	const { role, matchedGroups, problem } = decision;
	const who = `user ${user.id} (${user.email})`;
	const why = `mapped groups: ${JSON.stringify(matchedGroups)}${problem ? `; ${problem}` : ''}`;

	const outcome = await getPrisma().$transaction(async (tx) => {
		const current = await tx.user.findUnique({
			where: { id: user.id },
			select: { role: true },
		});
		if (!current) throw new Error(`[sso-groups] ${who} no longer exists`);
		if (current.role === role) return { previous: current.role, kept: false };

		if (isExactAdmin(current.role) && !isExactAdmin(role)) {
			// Two admins who lose the role at once must not each count the other.
			await tx.$queryRaw`
				SELECT id FROM frontend."user" WHERE role = ${Role.Admin} ORDER BY id FOR UPDATE`;
			const otherAdmins = await tx.user.count({
				where: { id: { not: user.id }, role: Role.Admin },
			});
			if (removesLastExactAdmin(current.role, role, otherAdmins)) {
				return { previous: current.role, kept: true };
			}
		}
		await tx.user.update({ where: { id: user.id }, data: { role } });
		if (role === null) await tx.session.deleteMany({ where: { userId: user.id } });
		return { previous: current.role, kept: false };
	});

	if (outcome.kept) {
		console.warn(`[sso-groups] ${who} stays admin as the last admin; ${why}`);
	} else if (outcome.previous !== role) {
		console.info(
			`[sso-groups] role of ${who} changed from ${outcome.previous ?? 'none'} ` +
				`to ${role ?? 'none'}; ${why}`,
		);
	}
};

/** Options for Better Auth's `sso` plugin that keep roles in step with groups. */
export const ssoGroupRoleOptions = (
	config: SsoGroupRoleConfig,
): Pick<SSOOptions, 'resolveUser' | 'provisionUser' | 'provisionUserOnEveryLogin'> => ({
	resolveUser: async (input, { database }) => {
		const decision = decideSsoGroupRole(
			config,
			input.protocol === 'oidc'
				? [input.verifiedIdTokenClaims, input.providerClaims]
				: [input.providerAttributes],
		);
		await signInDecision.set(decision);
		if (decision.role !== null) return { action: 'continue' };

		// Use only the sign-in's own transaction in here. Every sign-in holds one, so
		// a login rush that needs a second connection each would drain the pool.
		const account = await database.findOne<{ userId: string }>({
			model: 'account',
			where: [
				{ field: 'providerId', value: input.providerId },
				{ field: 'accountId', value: input.accountKey.accountId },
			],
		});
		const user =
			account &&
			(await database.findOne<RoleHolder>({
				model: 'user',
				where: [{ field: 'id', value: account.userId }],
			}));
		if (user) {
			if (isBootstrapAdmin(user.email)) return { action: 'continue' };
			if (isExactAdmin(user.role)) {
				const otherAdmins = await database.count({
					model: 'user',
					where: [
						{ field: 'role', value: Role.Admin },
						{ field: 'id', operator: 'ne', value: user.id },
					],
				});
				if (removesLastExactAdmin(user.role, null, otherAdmins)) {
					return { action: 'continue' };
				}
			}
			await refusedUser.set(user);
		}
		console.warn(
			`[sso-groups] refused the sign-in of ${input.providerUser.email}: ` +
				(decision.problem ?? 'the user is in no mapped group'),
		);
		return { action: 'reject', code: SSO_DENIED_ERROR };
	},
	provisionUserOnEveryLogin: true,
	provisionUser: async ({ user }) => {
		if (isBootstrapAdmin(user.email)) return;
		const decision = await signInDecision.get();
		if (!decision) throw new Error('[sso-groups] the sign-in has no role decision');
		if (decision.role === null) {
			// `resolveUser` lets a user of no mapped group in only as the last admin.
			console.warn(
				`[sso-groups] user ${user.id} (${user.email}) is the last admin and stays so`,
			);
			return;
		}
		if (decision.problem) {
			console.warn(`[sso-groups] ${decision.problem}: user ${user.id} (${user.email})`);
		}
		await applyRole(user, decision);
	},
});

/**
 * Take the role and sessions of an existing user whose sign-in was just refused.
 * Runs after the request, since the refusal rolls back all its own changes.
 */
export const revokeRefusedUser = async (): Promise<void> => {
	const user = await refusedUser.get();
	const decision = await signInDecision.get();
	if (user && decision) await applyRole(user, decision);
};

/** Accounts whose role comes from their groups, so it can't be edited in the app. */
export const ssoGroupRoleUserIds = async (userId?: string): Promise<string[]> => {
	if (!getSsoGroupRoleConfig()) return [];
	const users = await getPrisma().user.findMany({
		where: { id: userId, accounts: { some: { providerId: { not: CREDENTIAL_PROVIDER } } } },
		select: { id: true, email: true },
	});
	return users.filter((user) => !isBootstrapAdmin(user.email)).map((user) => user.id);
};
