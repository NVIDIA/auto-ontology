// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { withPermission } from '@/auth/with-auth';
import { PROMPT_FIELDS, isDatabaseField, normalizeDatabase } from '@/lib/customPrompts';

// List every custom prompt: the instance-wide prompt overrides the agent uses.
export const GET = withPermission({ prompt: ['read'] })(async () => {
	const prisma = getPrisma();
	const prompts = await prisma.prompt.findMany({ select: PROMPT_FIELDS });
	return NextResponse.json(prompts);
});

// Create a custom prompt from `content`, which defaults to empty when omitted.
// `database` scopes it to one catalog database; omitted, null or blank, it is
// about every database.
export const POST = withPermission({ prompt: ['create'] })(async (req) => {
	const prisma = getPrisma();
	const body = await req.json();
	if (!isDatabaseField(body.database)) {
		return NextResponse.json({ error: 'database must be a string or null' }, { status: 400 });
	}
	const prompt = await prisma.prompt.create({
		data: {
			content: body.content ?? '',
			database: normalizeDatabase(body.database ?? null),
		},
		select: PROMPT_FIELDS,
	});
	return NextResponse.json(prompt, { status: 201 });
});
