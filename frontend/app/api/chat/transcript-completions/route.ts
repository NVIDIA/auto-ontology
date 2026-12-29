// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { buildInternalIdentityHeaders } from '@/lib/internalIdentity';
import { buildGatewayHeaders } from '@/lib/server/gatewayAuth';

const PYTHON_API_URL = process.env.PYTHON_API_URL ?? 'http://127.0.0.1:3001';
export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

// Ask one question about one upload scope as the signed-in caller. This route
// has neither warehouse credentials nor a persisted chat to finish on disconnect.
export const POST = withPermission({ chat: ['use'] })(async (req, { user }) => {
	let upstream: Response;
	try {
		upstream = await fetch(`${PYTHON_API_URL}/api/chat/transcript-completions`, {
			method: 'POST',
			body: await req.text(),
			signal: req.signal,
			headers: {
				'Content-Type': 'application/json',
				Accept: 'text/event-stream',
				'Accept-Encoding': 'identity',
				...buildGatewayHeaders(),
				...buildInternalIdentityHeaders(user.id),
			},
		});
	} catch {
		return new Response('Backend connection failed', { status: 502 });
	}
	return new Response(upstream.body, {
		status: upstream.status,
		headers: {
			'Content-Type': upstream.headers.get('content-type') ?? 'application/json',
			'Cache-Control': 'private, no-store',
			'X-Accel-Buffering': 'no',
		},
	});
});
