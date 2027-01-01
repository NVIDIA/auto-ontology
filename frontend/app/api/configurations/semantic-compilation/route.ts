// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { withPermission } from '@/auth/with-auth';
import { isFlagEnabled } from '@/lib/configurations';
import { triggerSemanticCompilation } from '@/lib/server/semanticCompilation';

// Key/value stored in the `configurations` table. The Python ingestion service
// reads this same key to decide whether to start its semantic scheduler.
const CONFIG_KEY = 'semantic_compilation_enabled';

// Report whether scheduled semantic compilation is enabled instance-wide.
export const GET = withPermission({ semanticCompilation: ['read'] })(async () => {
	return NextResponse.json({ enabled: await isFlagEnabled('semantic_compilation_enabled') });
});

// Turn scheduled semantic compilation on or off instance-wide (admin-only).
//
// Enabling also kicks off a compilation run immediately and starts the ingestion
// service's scheduler, so the change takes effect without a restart. That
// trigger is best-effort: the setting is still saved if the service is down, and
// the scheduler picks the flag up on its next boot.
export const PUT = withPermission({ semanticCompilation: ['manage'] })(async (req) => {
	const prisma = getPrisma();
	const body = await req.json();
	const enabled = body.enabled === true;
	const value = enabled ? 'true' : 'false';

	await prisma.configuration.upsert({
		where: { key: CONFIG_KEY },
		create: { key: CONFIG_KEY, value },
		update: { value },
	});

	if (enabled) await triggerSemanticCompilation();

	return NextResponse.json({ enabled });
});
