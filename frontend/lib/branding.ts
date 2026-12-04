// SPDX-License-Identifier: Apache-2.0

import { connection } from 'next/server';
import { cache } from 'react';
import { getPrisma } from '@/lib/prisma';

import { hexColor } from '@/lib/branding-colors';

export const DEFAULT_BRAND_NAME = 'Auto Ontology — NVIDIA';

const NVIDIA_GREEN = '#76b900';
const defaults = {
	name: process.env.BRANDING_DEFAULT_NAME || DEFAULT_BRAND_NAME,
	primary: hexColor(process.env.BRANDING_DEFAULT_PRIMARY) ?? NVIDIA_GREEN,
	secondary: hexColor(process.env.BRANDING_DEFAULT_SECONDARY) ?? NVIDIA_GREEN,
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
	const primary = hexColor(saved?.primary) ?? defaults.primary;
	const secondary = hexColor(saved?.secondary) ?? defaults.secondary;
	const primaryForeground = hexColor(saved?.primaryForeground);
	const secondaryForeground = hexColor(saved?.secondaryForeground);
	return {
		name: saved?.name ?? defaults.name,
		primary,
		secondary,
		primaryForeground,
		secondaryForeground,
		customPrimary: primary.toLowerCase() !== NVIDIA_GREEN || primaryForeground !== null,
		customSecondary: secondary.toLowerCase() !== NVIDIA_GREEN || secondaryForeground !== null,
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
