// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** One uploaded file, as the File Management table lists it. */
export type UploadedFile = {
	id: string;
	name: string;
	/** Upper-case extension, e.g. `JSON`. */
	format: string;
	/** Size in bytes. */
	size: number;
	uploadedBy: string;
	/** ISO timestamp. */
	uploadedAt: string;
};

export type FileSortField = 'name' | 'format' | 'size' | 'uploadedBy' | 'uploadedAt';

export const fileFormat = (name: string): string => {
	const dot = name.lastIndexOf('.');
	return dot === -1 ? '' : name.slice(dot + 1).toUpperCase();
};

export const formatFileSize = (bytes: number): string => {
	if (bytes < 1024) return `${bytes} B`;
	const units = ['KB', 'MB', 'GB'];
	let value = bytes / 1024;
	let unit = 0;
	while (value >= 1024 && unit < units.length - 1) {
		value /= 1024;
		unit += 1;
	}
	return `${value >= 10 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
};
