// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Apply completed work together without waiting for other requests to finish. */
export const createFrameBatch = <T>(
	apply: (items: T[]) => void,
	schedule: (run: () => void) => number = (run) => requestAnimationFrame(run),
	cancel: (frame: number) => void = (frame) => cancelAnimationFrame(frame),
) => {
	let pending: T[] = [];
	let frame: number | null = null;

	return {
		enqueue(item: T) {
			pending.push(item);
			frame ??= schedule(() => {
				const batch = pending;
				pending = [];
				frame = null;
				apply(batch);
			});
		},
		clear() {
			if (frame != null) cancel(frame);
			frame = null;
			pending = [];
		},
	};
};
