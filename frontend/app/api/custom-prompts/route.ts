// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { withPermission } from '@/auth/with-auth';
import { PROMPT_FIELDS } from '@/lib/customPrompts';

// List every custom prompt: the instance-wide prompt overrides the agent uses.
export const GET = withPermission({ prompt: ['read'] })(async () => {
	const prisma = getPrisma();
	// The order the agent reads them in (`fetch_custom_prompts` in settings_dal.py).
	const prompts = await prisma.prompt.findMany({
		orderBy: [{ created_at: 'asc' }, { id: 'asc' }],
		select: PROMPT_FIELDS,
	});
	return NextResponse.json(prompts);
});

// Create a custom prompt from `content`, which defaults to empty when omitted.
export const POST = withPermission({ prompt: ['create'] })(async (req) => {
	const prisma = getPrisma();
	const body = await req.json();
	const prompt = await prisma.prompt.create({
		data: {
			content: body.content ?? '',
		},
		select: PROMPT_FIELDS,
	});
	return NextResponse.json(prompt, { status: 201 });
});
