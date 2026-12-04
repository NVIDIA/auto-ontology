// SPDX-License-Identifier: Apache-2.0

'use server';

import { revalidatePath } from 'next/cache';
import { z } from 'zod';
import { requireAdmin } from '@/auth/auth-guards';
import { getPrisma } from '@/lib/prisma';

import type { BrandingSaveState } from '@/types/branding';

const hex = z.string().regex(/^#[0-9a-f]{6}$/i);
const settings = z.object({
	name: z.string().trim().min(1).max(80),
	primary: hex,
	secondary: hex,
	primaryForeground: hex.nullable(),
	secondaryForeground: hex.nullable(),
});

const imageMime = (bytes: Buffer): string | undefined => {
	if (bytes.subarray(0, 8).equals(Buffer.from('89504e470d0a1a0a', 'hex'))) return 'image/png';
	if (bytes.subarray(0, 3).equals(Buffer.from('ffd8ff', 'hex'))) return 'image/jpeg';
	if (bytes.subarray(0, 4).toString() === 'RIFF' && bytes.subarray(8, 12).toString() === 'WEBP')
		return 'image/webp';
	if (bytes.subarray(0, 4).equals(Buffer.from('00000100', 'hex'))) return 'image/x-icon';
	const text = bytes.toString('utf8').trimStart();
	if (/^(?:<\?xml[^?]*\?>\s*)?<svg(?:\s|>)/i.test(text) && !/<!DOCTYPE|<!ENTITY/i.test(text))
		return 'image/svg+xml';
};

const readAsset = async (form: FormData, asset: 'logo' | 'favicon') => {
	const mode = form.get(`${asset}Mode`);
	if (mode === 'default') return { url: null, mime: null, bytes: null };
	if (mode === 'url') {
		const raw = String(form.get(`${asset}Url`) ?? '').trim();
		const url = raw.length <= 2048 ? URL.parse(raw) : null;
		if (!url || !['https:', 'http:'].includes(url.protocol) || url.username || url.password)
			throw new Error(`Enter a valid HTTP or HTTPS URL for the ${asset}.`);
		return { url: url.href, mime: null, bytes: null };
	}
	const file = form.get(`${asset}File`);
	if (mode !== 'upload') throw new Error(`Choose a source for the ${asset}.`);
	if (!(file instanceof File) || file.size === 0) {
		const previous = await getPrisma().branding.findUnique({
			where: { id: 1 },
			select: { logoMime: true, faviconMime: true },
		});
		if (asset === 'logo' ? previous?.logoMime : previous?.faviconMime) return;
		throw new Error(`Choose an image to upload for the ${asset}.`);
	}
	if (file.size > 384 * 1024) throw new Error(`The ${asset} must be 384 KB or smaller.`);
	const bytes = Buffer.from(await file.arrayBuffer());
	const mime = imageMime(bytes);
	if (!mime) throw new Error(`Choose a PNG, JPEG, WebP, SVG or ICO for the ${asset}.`);
	return { url: null, mime, bytes };
};

export const saveBranding = async (
	_previous: BrandingSaveState,
	form: FormData,
): Promise<BrandingSaveState> => {
	await requireAdmin();
	const parsed = settings.safeParse({
		name: form.get('name'),
		primary: form.get('primary'),
		secondary: form.get('secondary'),
		primaryForeground: form.get('primaryForeground'),
		secondaryForeground: form.get('secondaryForeground'),
	});
	if (!parsed.success) return { error: 'Enter a name and valid six-digit hex colors.' };

	let logo, favicon;
	try {
		[logo, favicon] = await Promise.all([readAsset(form, 'logo'), readAsset(form, 'favicon')]);
	} catch (error) {
		return { error: error instanceof Error ? error.message : 'Could not read the images.' };
	}
	const data = {
		...parsed.data,
		...(logo && { logoUrl: logo.url, logoMime: logo.mime, logoBytes: logo.bytes }),
		...(favicon && {
			faviconUrl: favicon.url,
			faviconMime: favicon.mime,
			faviconBytes: favicon.bytes,
		}),
	};
	await getPrisma().branding.upsert({
		where: { id: 1 },
		create: { id: 1, ...data },
		update: data,
	});
	revalidatePath('/', 'layout');
	return { saved: true };
};
