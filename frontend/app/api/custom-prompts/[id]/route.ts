// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { withPermission } from '@/auth/with-auth';
import { PROMPT_FIELDS, clearsDigest } from '@/lib/customPrompts';

type Ctx = { params: Promise<{ id: string }> };

// A save retries when another save lands between its read and its write.
const SAVE_ATTEMPTS = 3;

const notFound = () => NextResponse.json({ error: 'Custom prompt not found' }, { status: 404 });

// Fetch one custom prompt by id; 404 when no prompt has that id.
export const GET = withPermission<Ctx>({ prompt: ['read'] })(async (_req, { params }) => {
	const prisma = getPrisma();
	const { id } = await params;
	const prompt = await prisma.prompt.findUnique({ where: { id }, select: PROMPT_FIELDS });

	if (!prompt) {
		return notFound();
	}

	return NextResponse.json(prompt);
});

// Update a custom prompt's text. `content` is the only writable field, and a
// body without it leaves the prompt unchanged. Changed content empties the
// digests, so every database's next semantic compile digests the new text. The
// write applies only while the stored text is the one compared, so a save
// racing another cannot keep digests of text that is no longer there.
export const PATCH = withPermission<Ctx>({ prompt: ['update'] })(async (req, { params }) => {
	const prisma = getPrisma();
	const { id } = await params;
	const body = await req.json();

	for (let attempt = 0; attempt < SAVE_ATTEMPTS; attempt++) {
		const current = await prisma.prompt.findUnique({ where: { id }, select: PROMPT_FIELDS });
		if (!current) {
			return notFound();
		}
		if (typeof body.content !== 'string') {
			return NextResponse.json(current);
		}
		const { count } = await prisma.prompt.updateMany({
			where: { id, content: current.content },
			data: clearsDigest(current.content, body.content)
				? { content: body.content, digests: {} }
				: { content: body.content },
		});
		if (count === 1) {
			return NextResponse.json({ ...current, content: body.content });
		}
	}
	return NextResponse.json(
		{ error: 'The prompt kept changing while it was saved; try again' },
		{ status: 409 },
	);
});

// Delete a custom prompt permanently. Answers 204 with no body, also when it is
// already gone, so a retry after a lost response completes.
export const DELETE = withPermission<Ctx>({ prompt: ['delete'] })(async (_req, { params }) => {
	const prisma = getPrisma();
	const { id } = await params;
	await prisma.prompt.deleteMany({ where: { id } });
	return new Response(null, { status: 204 });
});
