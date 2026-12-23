// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * A user's photo is held on the account as a data URL (see My Profile), which
 * is too heavy to repeat on every row of a list that names many people. Lists
 * carry this URL instead, and the browser fetches and caches each photo once.
 *
 * `updatedAt` is in the URL so a new photo is a new address, and the old one
 * can be cached for as long as the browser likes.
 */
export const userPhotoUrl = (user: {
	id: string;
	image: string | null;
	updatedAt: Date;
}): string | null => {
	if (!user.image) return null;
	// A photo held as a data URL is served from the endpoint; an address the account
	// holds (an HTTPS image from the sign-in provider) is already light, so it is used as is.
	return /^data:/i.test(user.image)
		? `/api/users/${encodeURIComponent(user.id)}/photo?v=${user.updatedAt.getTime()}`
		: user.image;
};

// Raster types only: an SVG served from our own origin can carry script.
const DATA_URL = /^data:(image\/(?:png|jpe?g|webp|gif));base64,(.+)$/i;

/** The photo's type and bytes, or null when the account has none, or holds something else. */
export const decodePhoto = (image: string | null): { type: string; bytes: Buffer } | null => {
	const match = image ? DATA_URL.exec(image) : null;
	return match ? { type: match[1], bytes: Buffer.from(match[2], 'base64') } : null;
};
