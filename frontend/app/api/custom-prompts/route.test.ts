// SPDX-FileCopyrightText: Copyright (c) 2026 deepinsight coder
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, vi } from 'vitest';
import { GET, POST } from './route';
import { GET as GET_ONE, PATCH } from './[id]/route';

const prompt = vi.hoisted(() => ({
	findMany: vi.fn(),
	findUnique: vi.fn(),
	create: vi.fn(),
	updateMany: vi.fn(),
}));

// Vitest runs without a config here, so nothing resolves the `@/` alias.
vi.mock('@/lib/prisma', () => ({ getPrisma: () => ({ prompt }) }));
vi.mock('@/lib/customPrompts', () => import('../../../lib/customPrompts'));
vi.mock('@/auth/with-auth', () => ({ withPermission: () => (handler: unknown) => handler }));

const url = 'http://localhost/api/custom-prompts';
const row = { id: 'a', content: 'A', created_at: '2026-01-01T00:00:00.000Z' };
const select = { id: true, content: true, created_at: true };
const ctx = { params: Promise.resolve({ id: 'a' }) };

beforeEach(() => vi.resetAllMocks());

describe('GET /api/custom-prompts', () => {
	it('lists oldest first, with id breaking ties', async () => {
		prompt.findMany.mockResolvedValue([row, { ...row, id: 'b', content: '' }]);

		const res = await GET(new Request(url));

		expect(prompt.findMany).toHaveBeenCalledWith({
			orderBy: [{ created_at: 'asc' }, { id: 'asc' }],
			select,
		});
		// The agent skips an empty prompt; the list still shows it.
		expect(await res.json()).toEqual([row, { ...row, id: 'b', content: '' }]);
	});
});

describe('created_at', () => {
	const body = JSON.stringify({ content: 'A', created_at: '1999-01-01T00:00:00.000Z' });

	it('is ignored when a create sends it', async () => {
		prompt.create.mockResolvedValue(row);

		const res = await POST(new Request(url, { method: 'POST', body }));

		expect(prompt.create).toHaveBeenCalledWith({ data: { content: 'A' }, select });
		expect(await res.json()).toEqual(row);
	});

	it('is left alone by an update, even one that sends it', async () => {
		prompt.findUnique.mockResolvedValue({ ...row, content: 'before' });
		prompt.updateMany.mockResolvedValue({ count: 1 });

		const res = await PATCH(new Request(`${url}/a`, { method: 'PATCH', body }), ctx);

		expect(prompt.updateMany).toHaveBeenCalledWith({
			where: { id: 'a', content: 'before' },
			data: { content: 'A', digests: {} },
		});
		expect(await res.json()).toEqual(row);
	});

	it('is returned for a single prompt', async () => {
		prompt.findUnique.mockResolvedValue(row);

		const res = await GET_ONE(new Request(`${url}/a`), ctx);

		expect(prompt.findUnique).toHaveBeenCalledWith({ where: { id: 'a' }, select });
		expect(await res.json()).toEqual(row);
	});
});
