// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { withPermission } from '@/auth/with-auth';
import { acronymSelect } from '@/lib/apiSelects';
import { supplementEdit } from '@/lib/supplements';
import { acronymPatchBody } from './openapi';

type Ctx = { params: Promise<{ id: string }> };

// A save retries when another save lands between its read and its write.
const SAVE_ATTEMPTS = 3;

const notFound = () => NextResponse.json({ error: 'Supplement not found' }, { status: 404 });

// Update a Supplement's name or description.
//
// Both fields are optional and only the ones present in the body are written,
// so a partial body leaves the rest of the record untouched. A changed name or
// description empties the digests, so every database's next semantic compile
// digests the new text. The write applies only while the stored text is the
// one compared, so a save racing another cannot keep digests of text that is
// no longer there.
export const PATCH = withPermission<Ctx>({ acronym: ['update'] })(async (req, { params }) => {
	const prisma = getPrisma();
	const { id } = await params;
	let raw: unknown;
	try {
		raw = await req.json();
	} catch {
		return NextResponse.json({ error: 'Body must be JSON.' }, { status: 400 });
	}
	const parsed = acronymPatchBody.safeParse(raw);
	if (!parsed.success) {
		return NextResponse.json({ error: 'Body must be a JSON object.' }, { status: 400 });
	}
	const body = parsed.data;

	for (let attempt = 0; attempt < SAVE_ATTEMPTS; attempt++) {
		const current = await prisma.acronym.findUnique({ where: { id }, select: acronymSelect });
		if (!current) {
			return notFound();
		}
		const { count } = await prisma.acronym.updateMany({
			where: { id, name: current.name, description: current.description },
			data: supplementEdit(current, body),
		});
		if (count === 1) {
			const saved = await prisma.acronym.findUnique({ where: { id }, select: acronymSelect });
			return saved ? NextResponse.json(saved) : notFound();
		}
	}
	return NextResponse.json(
		{ error: 'The Supplement kept changing while it was saved; try again' },
		{ status: 409 },
	);
});

// Delete an acronym permanently. Answers 204 with no body.
export const DELETE = withPermission<Ctx>({ acronym: ['delete'] })(async (_req, { params }) => {
	const prisma = getPrisma();
	const { id } = await params;
	await prisma.acronym.delete({ where: { id } });
	return new Response(null, { status: 204 });
});
