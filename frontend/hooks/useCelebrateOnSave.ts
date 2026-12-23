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
 * The confetti is for a whole entity that is certified, never a partly certified
 * one. Each recorded write says whether it left the entity fully certified
 * (`whole`, which defaults to `certified` for entities with a single flag); a
 * write that leaves it partial clears the session.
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
		return (key: string, certified: boolean, whole: boolean = certified) => {
			if (startedIn !== session.current) return;
			if (!whole) certifiedKeys.current.clear();
			else if (certified) certifiedKeys.current.add(key);
			else certifiedKeys.current.delete(key);
		};
	}, []);

	/** Call after a successful Save: plays the confetti if the entity was newly certified in full. */
	const celebrate = useCallback(() => {
		const shouldCelebrate = certifiedKeys.current.size > 0;
		reset();
		if (shouldCelebrate) launchConfetti();
	}, [reset]);

	return { begin, reset, celebrate };
};
