// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from 'vitest';
import { filesForDraftCleanup } from './database-uploads';

it('only offers draft uploads and the currently reused version on cancel', () => {
	const first = `.uploads/${'a'.repeat(64)}/orders.db`;
	const second = `.uploads/${'b'.repeat(64)}/orders.db`;
	const uploads = [first];
	expect(filesForDraftCleanup(uploads, second, second)).toEqual([first, second]);
	expect(filesForDraftCleanup(uploads, first, first)).toEqual([first]);
	expect(filesForDraftCleanup(uploads, second, 'shared/orders.db')).toEqual([first]);
	expect(filesForDraftCleanup([], second, '')).toEqual([]);
	expect(filesForDraftCleanup([], '', first)).toEqual([]);
	expect(uploads).toEqual([first]);
});
