// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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
