// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PROXY_CACHE_CONTROL } from '@/auth/proxy-backend';
import { getPrisma } from '@/lib/prisma';
import { userPhotoUrl } from '@/lib/userPhoto';

type Row = Record<string, unknown>;

const isRow = (value: unknown): value is Row => typeof value === 'object' && value !== null;

const respond = (body: string, upstream: Response): Response =>
	new Response(body, {
		status: upstream.status,
		headers: {
			'Content-Type': upstream.headers.get('content-type') ?? 'application/json',
			'Cache-Control': upstream.headers.get('cache-control') ?? PROXY_CACHE_CONTROL,
		},
	});

/**
 * The owners list with each user's `image` — the address of their photo —
 * added. The backend cannot: accounts live in the `frontend` schema Prisma owns.
 *
 * Like `withTagAuthors`, any answer it cannot decorate goes back unchanged: a
 * missing photo must not lose the whole list.
 */
export const withOwnerPhotos = async (upstream: Response): Promise<Response> => {
	const body = await upstream.text();
	if (!upstream.ok) return respond(body, upstream);

	let payload: unknown;
	try {
		payload = JSON.parse(body);
	} catch {
		return respond(body, upstream);
	}
	if (!isRow(payload) || !Array.isArray(payload.data)) return respond(body, upstream);

	const owners = payload.data.filter(isRow);
	const ids = owners
		.filter((owner) => owner.kind === 'user' && typeof owner.id === 'string')
		.map((owner) => owner.id as string);
	if (ids.length === 0) return respond(body, upstream);

	try {
		const users = await getPrisma().user.findMany({
			where: { id: { in: ids }, image: { not: null } },
			select: { id: true, image: true, updatedAt: true },
		});
		const photos = new Map(users.map((user) => [user.id, userPhotoUrl(user)]));
		for (const owner of owners) {
			if (owner.kind === 'user') owner.image = photos.get(owner.id as string) ?? null;
		}
	} catch {
		return respond(body, upstream);
	}
	return respond(JSON.stringify(payload), upstream);
};
