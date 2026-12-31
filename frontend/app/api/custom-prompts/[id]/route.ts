// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { withPermission } from '@/auth/with-auth';
import {
	PROMPT_FIELDS,
	clearsDigest,
	isDatabaseField,
	normalizeDatabase,
} from '@/lib/customPrompts';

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

// Update a custom prompt's text and the database it is scoped to. `content`
// and `database` are the writable fields; a field left out keeps its value,
// and a null or blank `database` scopes the prompt to every database. A
// changed text or scope empties the digests, so the next semantic compile of
// each database in scope digests it again, and those left out of scope drop
// what it gave them. The write applies only while the stored text and scope
// are the ones compared, so a save racing another cannot keep digests that no
// longer hold.
export const PATCH = withPermission<Ctx>({ prompt: ['update'] })(async (req, { params }) => {
	const prisma = getPrisma();
	const { id } = await params;
	const body = await req.json();
	if (!isDatabaseField(body.database)) {
		return NextResponse.json({ error: 'database must be a string or null' }, { status: 400 });
	}

	for (let attempt = 0; attempt < SAVE_ATTEMPTS; attempt++) {
		const current = await prisma.prompt.findUnique({ where: { id }, select: PROMPT_FIELDS });
		if (!current) {
			return notFound();
		}
		const hasContent = typeof body.content === 'string';
		if (!hasContent && body.database === undefined) {
			return NextResponse.json(current);
		}
		const next = {
			content: hasContent ? (body.content as string) : current.content,
			database:
				body.database === undefined ? current.database : normalizeDatabase(body.database),
		};
		const { count } = await prisma.prompt.updateMany({
			where: { id, content: current.content, database: current.database },
			data: clearsDigest(current, next) ? { ...next, digests: {} } : next,
		});
		if (count === 1) {
			return NextResponse.json({ id, ...next });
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
