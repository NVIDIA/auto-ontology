// SPDX-License-Identifier: Apache-2.0

import { connection } from 'next/server';
import { cache } from 'react';
import { getPrisma } from '@/lib/prisma';

import { hexColor } from '@/lib/branding-colors';

const defaults = {
	name: process.env.BRANDING_DEFAULT_NAME || 'Auto Ontology — NVIDIA',
	primary: hexColor(process.env.BRANDING_DEFAULT_PRIMARY) ?? '#76b900',
	secondary: hexColor(process.env.BRANDING_DEFAULT_SECONDARY) ?? '#76b900',
	logo: process.env.BRANDING_DEFAULT_LOGO || '/favicon.svg',
	favicon: process.env.BRANDING_DEFAULT_FAVICON || '/favicon.svg',
};

export const getBranding = cache(async () => {
	await connection();
	const saved = await getPrisma().branding.findUnique({
		where: { id: 1 },
		select: {
			name: true,
			primary: true,
			secondary: true,
			primaryForeground: true,
			secondaryForeground: true,
			logoUrl: true,
			logoMime: true,
			faviconUrl: true,
			faviconMime: true,
			updatedAt: true,
		},
	});
	const version = saved?.updatedAt.getTime();
	return {
		name: saved?.name ?? defaults.name,
		primary: hexColor(saved?.primary) ?? defaults.primary,
		secondary: hexColor(saved?.secondary) ?? defaults.secondary,
		primaryForeground: hexColor(saved?.primaryForeground),
		secondaryForeground: hexColor(saved?.secondaryForeground),
		logo: saved?.logoMime
			? `/api/branding/logo?v=${version}`
			: (saved?.logoUrl ?? defaults.logo),
		favicon: saved?.faviconMime
			? `/api/branding/favicon?v=${version}`
			: (saved?.faviconUrl ?? defaults.favicon),
		logoUrl: saved?.logoUrl ?? '',
		faviconUrl: saved?.faviconUrl ?? '',
		logoMode: saved?.logoMime ? 'upload' : saved?.logoUrl ? 'url' : 'default',
		faviconMode: saved?.faviconMime ? 'upload' : saved?.faviconUrl ? 'url' : 'default',
	} as const;
});

export type Branding = Awaited<ReturnType<typeof getBranding>>;
