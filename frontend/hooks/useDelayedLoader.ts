// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState } from 'react';

/**
 * Splits a loading flag into "is the data busy" and "should a loader be on screen".
 *
 * - A load that finishes within `delayMs` never shows the loader, so an instant load
 *   does not flash it.
 * - Once shown, the loader stays at least `minMs`, so a load that ends just after the
 *   delay does not flicker.
 * - A long load keeps the loader up as long as it takes.
 *
 * `busy` is true while loading or while the loader is still on screen; use it to gate
 * content. `visible` is what the loader itself should render on.
 */
export const useDelayedLoader = (
	active: boolean,
	delayMs: number,
	minMs: number,
): { busy: boolean; visible: boolean } => {
	const [visible, setVisible] = useState(false);
	const shownAtRef = useRef(0);

	useEffect(() => {
		if (active) {
			if (visible) return undefined;
			const timer = setTimeout(() => {
				shownAtRef.current = Date.now();
				setVisible(true);
			}, delayMs);
			return () => clearTimeout(timer);
		}
		if (!visible) return undefined;
		const remaining = Math.max(0, minMs - (Date.now() - shownAtRef.current));
		const timer = setTimeout(() => setVisible(false), remaining);
		return () => clearTimeout(timer);
	}, [active, visible, delayMs, minMs]);

	return { busy: active || visible, visible };
};
