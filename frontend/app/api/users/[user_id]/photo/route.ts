// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { decodePhoto } from '@/lib/userPhoto';
import { getPrisma } from '@/lib/prisma';

// A person's profile photo, as an image. Readable by anyone who can open the
// catalog: the same people who may see who owns or authored something.
//
// The address carries the photo's version (`?v=`), so it never changes under a
// URL and a browser may keep it.
export const GET = withPermission({ catalog: ['read'] })(async (_req, { params }) => {
	const { user_id: raw } = await params;
	const userId = Array.isArray(raw) ? raw[0] : raw;
	if (userId == null) return new Response(null, { status: 404 });
	const row = await getPrisma().user.findUnique({
		where: { id: userId },
		select: { image: true },
	});
	const photo = decodePhoto(row?.image ?? null);
	if (photo == null) return new Response(null, { status: 404 });
	return new Response(new Uint8Array(photo.bytes), {
		headers: {
			'Content-Type': photo.type,
			'Cache-Control': 'private, max-age=31536000, immutable',
		},
	});
});
