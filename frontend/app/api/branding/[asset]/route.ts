// SPDX-License-Identifier: Apache-2.0

import { withPublic } from '@/auth/with-auth';
import { getPrisma } from '@/lib/prisma';

export const GET = withPublic<{ params: Promise<{ asset: string }> }>(
	async (_request, { params }) => {
		const { asset } = await params;
		if (asset !== 'logo' && asset !== 'favicon') return new Response(null, { status: 404 });
		const branding = await getPrisma().branding.findUnique({
			where: { id: 1 },
			select: { logoMime: true, logoBytes: true, faviconMime: true, faviconBytes: true },
		});
		const bytes = asset === 'logo' ? branding?.logoBytes : branding?.faviconBytes;
		const mime = asset === 'logo' ? branding?.logoMime : branding?.faviconMime;
		if (!bytes || !mime) return new Response(null, { status: 404 });
		return new Response(new Uint8Array(bytes), {
			headers: {
				'Content-Type': mime,
				'Cache-Control': 'no-cache',
				'Content-Security-Policy': "sandbox; default-src 'none'; style-src 'unsafe-inline'",
				'X-Content-Type-Options': 'nosniff',
			},
		});
	},
);
