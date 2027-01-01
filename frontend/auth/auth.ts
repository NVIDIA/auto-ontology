// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { betterAuth } from 'better-auth';
import { prismaAdapter } from 'better-auth/adapters/prisma';
import { admin } from 'better-auth/plugins/admin';
import { nextCookies } from 'better-auth/next-js';
import { APIError, createAuthMiddleware, getAuthoritativeSessionFromCtx } from 'better-auth/api';
import { sso } from '@better-auth/sso';
import { apiKey } from '@better-auth/api-key';
import { mcp } from '@better-auth/mcp';
import { getCurrentAdapter } from '@better-auth/core/context';
import { getPrisma } from '@/lib/prisma';
import { ac, roles } from '@/auth/auth-access';
import { isExactAdmin, removesLastExactAdmin, storedRole } from '@/auth/exact-admin';
import {
	getSsoGroupRoleConfig,
	ssoGroupRoleOptions,
	ssoGroupRoleUserIds,
	revokeRefusedUser,
} from '@/auth/sso-group-sync';
import { SSO_ROLE_LOCKED_REASON, SSO_SCOPES } from '@/constants/sso';
import { Role } from '@/enums/auth';

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
	typeof value === 'object' && value !== null && !Array.isArray(value);

const roleList = (value: unknown): string[] | null => {
	if (typeof value === 'string') return [value];
	if (Array.isArray(value) && value.every((role): role is string => typeof role === 'string')) {
		return value;
	}
	return null;
};

const sameRoles = (left: string[], right: string[]): boolean =>
	left.length === right.length && left.every((role) => right.includes(role));

const isHttpRedirectUri = (value: unknown): value is string => {
	if (typeof value !== 'string') return false;
	try {
		const url = new URL(value);
		return url.protocol === 'http:' || url.protocol === 'https:';
	} catch {
		return false;
	}
};

const prisma = getPrisma();

/** Other accounts whose role is exactly `admin`, matching `is_admin`. */
const otherExactAdminCount = (userId: string): Promise<number> =>
	prisma.user.count({
		where: { id: { not: userId }, role: Role.Admin },
	});

// During `next build` the module is evaluated but no auth request is handled,
// so a real secret/origin isn't needed. Fall back to a build-only placeholder
// for the secret so construction doesn't fail; runtime values come from env.
const isBuildPhase = process.env.NEXT_PHASE === 'phase-production-build';

const mcpResource = (): string => {
	const publicUrl = process.env.AUTO_ONTOLOGY_MCP_PUBLIC_URL?.replace(/\/+$/, '');
	if (publicUrl) return `${publicUrl}/mcp`;
	if (isBuildPhase) return 'https://mcp.invalid/mcp';
	return 'http://localhost:3003/mcp';
};

// Null when roles are assigned in the app, which is the default.
const ssoGroupRoles = isBuildPhase ? null : getSsoGroupRoleConfig();

/** True once at least one SSO provider has been registered. */
export const isSsoConfigured = async (): Promise<boolean> => (await prisma.ssoProvider.count()) > 0;

export const auth = betterAuth({
	// Project-scoped env var names, wired explicitly so they aren't tied to
	// Better Auth's BETTER_AUTH_* defaults.
	secret: process.env.AUTH_SECRET ?? (isBuildPhase ? 'next-build-time-placeholder' : undefined),
	baseURL: process.env.APP_URL,
	// Cursor's desktop callback is a custom-scheme URI. Without this, the
	// authorize/consent hop can fail origin checks after DCR succeeds.
	trustedOrigins: [
		process.env.APP_URL,
		'cursor://',
		'http://localhost:8787',
		'http://127.0.0.1:8787',
		'https://www.cursor.com',
	].filter((origin): origin is string => Boolean(origin)),
	// Deciding a role during an SSO sign-in (`resolveUser`) requires transactions.
	database: prismaAdapter(prisma, {
		provider: 'postgresql',
		transaction: ssoGroupRoles !== null,
	}),
	// Better Auth caps any /sign-in* path at 3 requests per 10s by default, which
	// rejects legitimate bursts: several parallel sessions for one account, or many
	// users behind one egress IP (the bucket is keyed by IP + path). Raise just that
	// path; the global default (100/10s) still applies everywhere else.
	rateLimit: {
		customRules: {
			'/sign-in/*': { window: 10, max: 20 },
		},
	},
	// Email/password sign-IN is enabled, but self-service sign-UP is disabled.
	// Credential accounts come from the bootstrap admin (see seed-admin.ts) or
	// from an admin invite link. Further users can also be provisioned via SSO.
	emailAndPassword: { enabled: true, disableSignUp: true },
	// Profile fields beyond Better Auth's own (name, image), set by the user on
	// the My Profile page.
	user: {
		additionalFields: {
			birthday: { type: 'string', required: false, input: true },
		},
	},
	// MCP clients (Cursor, the Python SDK) register loopback HTTP and
	// `cursor://` redirect URIs. Better Auth 1.7 defaults an omitted
	// `application_type` to `web`, and Cursor sometimes sends `web` itself —
	// either way the web-client rule rejects those URIs. This authorization
	// server exists for MCP, so DCR is always native.
	//
	// Unpatched Better Auth also rejects Cursor's host-bearing `cursor://`
	// callback (better-auth#10946). Cursor still registers loopback
	// `http://localhost:8787/callback` and `https://www.cursor.com/...`, which
	// native DCR accepts, so drop the custom-scheme extras rather than patch
	// the package.
	hooks: {
		before: createAuthMiddleware(async (ctx) => {
			if (ctx.path === '/oauth2/register') {
				const body = ctx.body;
				if (!isPlainObject(body)) return;
				return {
					context: {
						body: {
							...body,
							application_type: 'native',
							redirect_uris: Array.isArray(body.redirect_uris)
								? body.redirect_uris.filter(isHttpRedirectUri)
								: body.redirect_uris,
						},
					},
				};
			}

			if (ctx.path === '/sso/register') {
				// @better-auth/sso mounts this with only `sessionMiddleware` — any
				// signed-in user, viewer included, can otherwise register an OIDC
				// provider of their own choosing (see access.json: `sso: manage` is
				// admin-only, but nothing short of this hook enforces it on the
				// plugin's native route).
				const session = await getAuthoritativeSessionFromCtx(ctx);
				if (!session) throw new APIError('UNAUTHORIZED');
				const sessionRoles = session.user.role?.split(',') ?? [];
				if (!sessionRoles.includes(Role.Admin)) {
					throw new APIError('FORBIDDEN', {
						message: 'Registering an SSO provider requires the admin role.',
					});
				}
				return;
			}

			const body = ctx.body;
			if (!isPlainObject(body)) return;

			if (ctx.path === '/sign-in/sso' && ssoGroupRoles?.extraScopes.length) {
				const scopes = [...new Set([...SSO_SCOPES, ...ssoGroupRoles.extraScopes])];
				return { context: { body: { ...body, scopes } } };
			}

			const removesUser = ctx.path === '/admin/remove-user';
			const updateData =
				ctx.path === '/admin/update-user' && isPlainObject(body.data) ? body.data : null;
			const changesRole = updateData ? Object.hasOwn(updateData, 'role') : false;
			const roleValue =
				ctx.path === '/admin/set-role'
					? body.role
					: changesRole && updateData
						? updateData.role
						: undefined;
			const requestedRoles = roleList(roleValue);
			if ((!removesUser && !requestedRoles) || typeof body.userId !== 'string') return;

			// The admin plugin checks permissions and configured role names, but
			// it does not protect these application invariants. Enforce them on
			// the role-changing endpoints and on remove-user so a direct request
			// cannot bypass the matching UsersManager checks.
			const session = await getAuthoritativeSessionFromCtx(ctx);
			if (!session) return;
			const sessionRoles = session.user.role?.split(',') ?? [];
			if (!sessionRoles.includes(Role.Admin)) return;

			if (removesUser) {
				const targetUser = await prisma.user.findUnique({
					where: { id: body.userId },
					select: { role: true },
				});
				const otherExactAdmins = isExactAdmin(targetUser?.role)
					? await otherExactAdminCount(body.userId)
					: 0;
				if (removesLastExactAdmin(targetUser?.role, null, otherExactAdmins)) {
					throw new APIError('BAD_REQUEST', {
						message: 'The last admin cannot be deleted.',
					});
				}
				return;
			}

			if (!requestedRoles) return;

			const targetUser = await prisma.user.findUnique({
				where: { id: body.userId },
				select: { role: true },
			});
			const currentRoles = targetUser?.role?.split(',') ?? [];
			if (
				!sameRoles(currentRoles, requestedRoles) &&
				(await ssoGroupRoleUserIds(body.userId)).length > 0
			) {
				throw new APIError('BAD_REQUEST', { message: SSO_ROLE_LOCKED_REASON });
			}
			if (!targetUser?.role) return;

			if (body.userId === session.user.id && !sameRoles(currentRoles, requestedRoles)) {
				throw new APIError('BAD_REQUEST', {
					message: 'You cannot change your own role.',
				});
			}

			const nextRole = storedRole(requestedRoles);
			const otherExactAdmins =
				isExactAdmin(targetUser.role) && !isExactAdmin(nextRole)
					? await otherExactAdminCount(body.userId)
					: 0;
			if (removesLastExactAdmin(targetUser.role, nextRole, otherExactAdmins)) {
				throw new APIError('BAD_REQUEST', {
					message: 'The last admin cannot be made a viewer.',
				});
			}
		}),
		after: createAuthMiddleware(async () => {
			if (ssoGroupRoles) await revokeRefusedUser();
		}),
	},
	plugins: [
		// Two roles only: `admin` (user management) and `viewer` (everything else).
		admin({ ac, roles, adminRoles: [Role.Admin], defaultRole: Role.Viewer }),
		// Auto Ontology Allows only one SSO provider, so this makes the redirect URI static.
		// Better Auth's baseURL already includes `/api/auth`, so this becomes
		// APP_URL/api/auth/sso/callback — the URI the README tells the IdP to register.
		sso({
			redirectURI: '/sso/callback',
			...(ssoGroupRoles ? ssoGroupRoleOptions(ssoGroupRoles) : {}),
		}),
		// Machine-to-machine credentials: long-lived API tokens users mint for
		// scripts. The plugin owns hashing (SHA-256), expiry, and revocation; we
		// only pin the ergonomics. Tokens are verified explicitly in
		// auth/api-token.ts rather than via `enableSessionForAPIKeys` (left off,
		// its default), so a token never silently becomes a browser session.
		apiKey({
			// `auto_ontology_` makes a leaked token greppable in logs and recognisable to
			// secret scanners; `start` keeps the first few characters so the UI can
			// identify a token it can no longer read.
			defaultPrefix: 'auto_ontology_',
			defaultKeyLength: 48,
			startingCharactersConfig: { shouldStore: true, charactersLength: 10 },
			// A token without a name is unidentifiable in the revoke list.
			requireName: true,
			minimumNameLength: 1,
			maximumNameLength: 64,
			// The plugin's default is 10 requests per day, which would break any
			// real script. Throttling is the app-wide rateLimit's job, not the
			// token's.
			rateLimit: { enabled: false },
			// Non-expiring by default (a script's credential should not silently
			// die), but callers may opt into an expiry up to a year out.
			keyExpiration: { defaultExpiresIn: null, maxExpiresIn: 365 },
		}),
		// Makes Auto Ontology the authorization server that MCP clients log in against, so
		// the MCP server holds no client credentials and NVIDIA never needs a
		// redirect URI registered for it — the only one it ever sees is Auto Ontology's,
		// which SSO already uses. Clients register themselves, and those
		// registrations live in Postgres rather than on an MCP pod's disk.
		//
		// `loginPage` is where an unauthenticated authorize request is sent; from
		// there the existing SSO flow takes over, so human login is unchanged.
		mcp({
			loginPage: '/login',
			consentPage: '/oauth/consent',
			resource: mcpResource(),
			// UserInfo requires `openid`. Advertise it so MCP clients that copy
			// `scopes_supported` from authorization-server metadata include it.
			scopes: ['openid', 'profile', 'email', 'offline_access'],
			// The MCP server checks every token against Auto Ontology, so opaque tokens retain
			// immediate revocation without distributing resource-server credentials.
			disableJwtPlugin: true,
			// Keep RFC 7591 registration for existing MCP clients. Both switches are
			// required in 1.7; registration is no longer enabled by `mcp()` itself.
			allowDynamicClientRegistration: true,
			allowUnauthenticatedClientRegistration: true,
			// UserInfo is the bearer-authenticated replacement for getMcpSession.
			// Include the grant metadata FastMCP needs under private claim names.
			customUserInfoClaims: ({ jwt }) => ({
				'urn:auto-ontology:oauth:client_id': jwt.client_id,
				'urn:auto-ontology:oauth:scope': jwt.scope,
			}),
			// Every MCP call validates its token here. The app-wide limiter still
			// applies; the provider's 60/minute UserInfo limit is too low for agents.
			rateLimit: { userinfo: false },
		}),
		// Must be the last plugin so it can set cookies on outgoing responses.
		nextCookies(),
	],
	databaseHooks: {
		user: {
			create: {
				// Runs on Better Auth user.create (SSO JIT, not invite accept —
				// invites insert via Prisma). First account becomes admin and is
				// marked email-verified so it can later link an SSO identity.
				// Later SSO logins default to viewer unless the payload already
				// carries admin.
				before: async (user, context) => {
					// Count on the connection of a sign-in's open transaction, if any.
					const database = context && (await getCurrentAdapter(context.context.adapter));
					const userCount = await (database?.count({ model: 'user' }) ??
						prisma.user.count());
					const isFirstUser = userCount === 0;
					const name = user.name || user.email;
					if (isFirstUser) {
						return {
							data: { ...user, name, role: Role.Admin, emailVerified: true },
						};
					}
					return {
						data: {
							...user,
							name,
							role: user.role === Role.Admin ? Role.Admin : Role.Viewer,
						},
					};
				},
			},
		},
	},
});
