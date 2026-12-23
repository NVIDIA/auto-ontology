// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';

/**
 * Keeps a boolean `active` flag (typically "is loading") true for at least
 * `minMs` after it last turned true, so a loader animation is not cut off the
 * instant the data arrives. A flag that goes false earlier only has its
 * returned value delayed; it is never shortened.
 */
export const useMinimumDuration = (active: boolean, minMs: number): boolean => {
	const [prevActive, setPrevActive] = useState(active);
	// Counts how many times `active` has turned true, so each run restarts the timer.
	const [cycle, setCycle] = useState(active ? 1 : 0);
	// True once `minMs` has passed since the latest cycle started.
	const [elapsed, setElapsed] = useState(!active);

	// Adjust state during render when the prop flips (see react.dev "you might not need an effect").
	if (active !== prevActive) {
		setPrevActive(active);
		if (active) {
			setCycle(cycle + 1);
			setElapsed(false);
		}
	}

	useEffect(() => {
		if (cycle === 0) return;
		const timer = setTimeout(() => setElapsed(true), minMs);
		return () => clearTimeout(timer);
	}, [cycle, minMs]);

	return active || !elapsed;
};
