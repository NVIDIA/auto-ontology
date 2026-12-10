// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Longest photo the page takes in, before it is shrunk. */
export const MAX_PHOTO_BYTES = 5 * 1024 * 1024;

/** Side of the square the photo is stored at. */
const PHOTO_SIDE = 256;

/**
 * Crops the picture to a centred square and shrinks it, as a JPEG data URL
 * small enough to keep on the account itself: there is no file storage to put
 * a photo in.
 */
export const photoToDataUrl = async (file: File): Promise<string> => {
	const bitmap = await createImageBitmap(file);
	try {
		const side = Math.min(bitmap.width, bitmap.height);
		const canvas = document.createElement('canvas');
		canvas.width = PHOTO_SIDE;
		canvas.height = PHOTO_SIDE;
		const context = canvas.getContext('2d');
		if (context == null) throw new Error('Canvas is not available.');
		context.drawImage(
			bitmap,
			(bitmap.width - side) / 2,
			(bitmap.height - side) / 2,
			side,
			side,
			0,
			0,
			PHOTO_SIDE,
			PHOTO_SIDE,
		);
		return canvas.toDataURL('image/jpeg', 0.85);
	} finally {
		bitmap.close();
	}
};
