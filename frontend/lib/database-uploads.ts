// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { UploadCleanupResult } from '@/types/connection';

export const uploadName = (path: string) => path.split('/').at(-1) ?? path;
export const isUploadedPath = (path: string) => /^\.uploads\/[a-f0-9]{64}\/[^/]+$/.test(path);
export const uploadVersion = (path: string) => path.split('/')[1]?.slice(0, 8);

export const filesForDraftCleanup = (
	uploads: string[],
	reusedPath: string,
	currentPath?: string,
) =>
	reusedPath && reusedPath === currentPath && !uploads.includes(reusedPath)
		? [...uploads, reusedPath]
		: uploads;

export function describeCleanup(result: UploadCleanupResult): string {
	const groups = [
		['Files removed', result.removed],
		['Already removed', result.already_missing],
		['Files in use were kept', result.in_use],
		['Could not remove', result.failed],
	] as const;
	return groups
		.filter(([, paths]) => paths.length)
		.map(([label, paths]) => {
			const files = paths.map(
				(path) => `${uploadName(path)} (version ${uploadVersion(path)})`,
			);
			return `${label}: ${paths.length} — ${files.join(', ')}.`;
		})
		.join(' ');
}
