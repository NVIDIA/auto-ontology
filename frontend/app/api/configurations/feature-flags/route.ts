// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { withPermission } from '@/auth/with-auth';
import { getAllFlags } from '@/lib/configurations';
import { isFeatureFlagKey } from '@/lib/featureFlags';
import { triggerSemanticCompilation } from '@/lib/server/semanticCompilation';
import { featureFlagBody } from './openapi';

// Every registered flag and its current value, for Settings > Configuration.
export const GET = withPermission({ featureFlag: ['read'] })(async () => {
	const flags = await getAllFlags();
	return NextResponse.json({
		flags: Object.entries(flags).map(([key, enabled]) => ({ key, enabled })),
	});
});

// Turn one registered flag on or off instance-wide (admin-only).
//
// Writes the same `configurations` row the Python services read, so a stored
// value beats the flag's env var and registry default from the next read on.
export const PUT = withPermission({ featureFlag: ['manage'] })(async (req) => {
	let raw: unknown;
	try {
		raw = await req.json();
	} catch {
		return NextResponse.json({ error: 'Body must be JSON.' }, { status: 400 });
	}

	const parsed = featureFlagBody.safeParse(raw);
	if (!parsed.success) {
		return NextResponse.json(
			{ error: '`key` must be a string and `enabled` a boolean.' },
			{ status: 400 },
		);
	}
	const { key, enabled } = parsed.data;
	if (!isFeatureFlagKey(key)) {
		return NextResponse.json({ error: `Unknown feature flag "${key}".` }, { status: 400 });
	}

	const value = enabled ? 'true' : 'false';
	await getPrisma().configuration.upsert({
		where: { key },
		create: { key, value },
		update: { value },
	});

	// Same side effect as PUT /api/configurations/semantic-compilation, so either
	// route behaves the same.
	if (key === 'semantic_compilation_enabled' && enabled) await triggerSemanticCompilation();

	return NextResponse.json({ key, enabled });
});
