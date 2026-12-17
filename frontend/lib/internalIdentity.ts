// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import crypto from 'node:crypto';

export const INTERNAL_USER_HEADER = 'x-auto-ontology-user-id';
export const INTERNAL_USER_SIGNATURE_HEADER = 'x-auto-ontology-user-signature';

const DERIVED_KEY_LABEL = 'auto-ontology-internal-identity-v1';
const SIGNATURE_PREFIX = 'auto-ontology-internal-user:v1:';

const hasControlChars = (value: string): boolean => {
	for (let i = 0; i < value.length; i += 1) {
		const code = value.charCodeAt(i);
		if (code < 0x20 || code === 0x7f) return true;
	}
	return false;
};

const resolveSigningKey = (): Buffer => {
	const rawInternal = process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET;
	if (rawInternal !== undefined && rawInternal !== '') {
		const stripped = rawInternal.trim();
		if (!stripped) {
			throw new Error('AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET must not be whitespace-only');
		}
		return Buffer.from(stripped, 'utf8');
	}

	const rawAuth = process.env.AUTH_SECRET;
	if (rawAuth !== undefined) {
		const stripped = rawAuth.trim();
		if (stripped) {
			return crypto
				.createHmac('sha256', Buffer.from(stripped, 'utf8'))
				.update(DERIVED_KEY_LABEL, 'utf8')
				.digest();
		}
	}

	throw new Error(
		'Missing internal auth secret: set AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET or AUTH_SECRET',
	);
};

/**
 * Compute the lowercase hex HMAC-SHA256 signature binding `userId` for the
 * Next.js → FastAPI internal identity header.
 */
export const signInternalUser = (userId: string): string => {
	if (!userId || userId !== userId.trim() || hasControlChars(userId)) {
		throw new Error('Invalid internal user id');
	}
	return crypto
		.createHmac('sha256', resolveSigningKey())
		.update(`${SIGNATURE_PREFIX}${userId}`, 'utf8')
		.digest('hex');
};

/**
 * Forward and HMAC-sign the authenticated user identity across the private
 * Next.js → FastAPI hop so FastAPI can cryptographically verify the caller.
 */
export const buildInternalIdentityHeaders = (userId: string): Record<string, string> => ({
	[INTERNAL_USER_HEADER]: userId,
	[INTERNAL_USER_SIGNATURE_HEADER]: signInternalUser(userId),
});
