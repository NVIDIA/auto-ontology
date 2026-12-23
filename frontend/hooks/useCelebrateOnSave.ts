// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useRef } from 'react';
import { launchConfetti } from '@/lib/confetti';

/**
 * Certifying saves immediately from its dropdown, but the confetti waits for
 * the person to press Save. This tracks which items were certified during the
 * current edit session, by identity, so un-certifying one item never hides
 * another's celebration.
 *
 * `begin()` must be called before the write is awaited: the recorder it returns
 * is ignored if the session was reset (Cancel, Save or moving to another
 * entity) while the write was still in flight.
 */
export const useCelebrateOnSave = () => {
	const certifiedKeys = useRef(new Set<string>());
	const session = useRef(0);

	const reset = useCallback(() => {
		session.current += 1;
		certifiedKeys.current.clear();
	}, []);

	const begin = useCallback(() => {
		const startedIn = session.current;
		return (key: string, certified: boolean) => {
			if (startedIn !== session.current) return;
			if (certified) certifiedKeys.current.add(key);
			else certifiedKeys.current.delete(key);
		};
	}, []);

	/** Call after a successful Save: plays the confetti if anything was newly certified. */
	const celebrate = useCallback(() => {
		const shouldCelebrate = certifiedKeys.current.size > 0;
		reset();
		if (shouldCelebrate) launchConfetti();
	}, [reset]);

	return { begin, reset, celebrate };
};
