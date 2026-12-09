// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Forward a request to the Python (FastAPI) backend, preserving method, path,
// query, and body. Used by route handlers that need permission gating for
// endpoints that would otherwise be plain next.config rewrites — the wrapper
// (withPermission) enforces access, this just relays the call. The frontend and
// backend share the same `/api/...` path, so we forward the incoming pathname
// verbatim.
//
// Zone scoping is not applied here: zone membership stopped being an
// authorization boundary, so the backend's own `zone_ids` default (unscoped)
// is what every proxied call gets.

import { createHmac } from 'node:crypto';
import { SignJWT } from 'jose';
import { buildInternalIdentityHeaders } from '@/lib/internalIdentity';

const PYTHON_API_URL = process.env.PYTHON_API_URL ?? 'http://127.0.0.1:3001';

/** Issue a short-lived assertion after the caller's route permission check. */
export async function fileGrantHeaders(
	userId: string,
	method: string,
	pathname: string,
	conversationId?: string,
): Promise<Record<string, string>> {
	const secret = process.env.AUTH_SECRET ?? '';
	if (Buffer.byteLength(secret) < 32) return {};
	const key = createHmac('sha256', secret).update('auto-ontology:connection-uploads:v1').digest();
	const token = await new SignJWT(conversationId ? { conversation_id: conversationId } : {})
		.setProtectedHeader({ alg: 'HS256' })
		.setSubject(userId)
		.setIssuer('auto-ontology-frontend')
		.setAudience(method + ' ' + decodeURIComponent(pathname).replace(/\/$/, ''))
		.setIssuedAt()
		.setExpirationTime('60s')
		.sign(key);
	return { 'x-auto-ontology-upload-grant': token };
}

/**
 * What every proxied answer is allowed to be kept in, which is nothing shared.
 *
 * Every route that reaches this proxy is behind `withPermission`, so every
 * answer it relays is scoped to the caller who asked for it — `/api/tags` most
 * literally, since it carries author names only for a caller who may manage
 * tags. Next does not cache Route Handlers, so this is about the browser: a GET
 * that states no policy is left to heuristic freshness, and none of these
 * answers may be handed to the next person to use the machine.
 *
 * Exported because a wrapper that rebuilds one of these responses has to carry
 * it through rather than decide it again — see `withTagAuthors`.
 */
export const PROXY_CACHE_CONTROL = 'private, no-store';

/**
 * `userId` names the caller to the backend, for routes that record who did
 * something (a tag's `created_by`, for instance). Opt-in rather than always
 * forwarded, so a route that has no use for an identity does not imply one.
 *
 * It comes from `withPermission`'s already-resolved user, and the header set is
 * rebuilt from scratch below — so a client cannot smuggle in an identity of its
 * own choosing by sending the header itself.
 */
export async function proxyToBackend(
	req: Request,
	{
		userId,
		streamBody = false,
		fileGrantUserId,
	}: { userId?: string; streamBody?: boolean; fileGrantUserId?: string } = {},
): Promise<Response> {
	const incoming = new URL(req.url);
	const target = `${PYTHON_API_URL}${incoming.pathname}${incoming.search}`;

	const headers: Record<string, string> = { Accept: 'application/json' };
	const contentType = req.headers.get('content-type');
	if (contentType) headers['Content-Type'] = contentType;
	if (userId) Object.assign(headers, buildInternalIdentityHeaders(userId));

	if (fileGrantUserId) {
		Object.assign(
			headers,
			await fileGrantHeaders(fileGrantUserId, req.method, incoming.pathname),
		);
	}

	const hasBody = req.method !== 'GET' && req.method !== 'HEAD';
	const init: RequestInit & { duplex?: 'half' } = { method: req.method, headers };
	if (hasBody && streamBody) {
		init.body = req.body;
		init.duplex = 'half';
		init.signal = req.signal;
	} else if (hasBody) {
		init.body = await req.text();
	}
	const upstream = await fetch(target, init);

	// Relayed as bytes: decoding as text would replace every byte of a binary
	// answer, such as the Ossie export's zip, that is not valid UTF-8.
	const respBody = await upstream.arrayBuffer();
	return new Response(respBody, {
		status: upstream.status,
		headers: {
			'Content-Type': upstream.headers.get('content-type') ?? 'application/json',
			'Cache-Control': PROXY_CACHE_CONTROL,
		},
	});
}
