// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState, type RefObject } from 'react';

/** The nearest ancestor that scrolls vertically: the page body a sticky header sticks inside. */
const scrollParentOf = (element: HTMLElement): HTMLElement | null => {
	for (let node = element.parentElement; node != null; node = node.parentElement) {
		const { overflowY } = getComputedStyle(node);
		if (overflowY === 'auto' || overflowY === 'scroll') return node;
	}
	return null;
};

/**
 * Whether the scroll area around the element has scrolled at all. Put the ref
 * on a sticky header to show its divider only once content moves beneath it.
 */
export const useScrolled = <T extends HTMLElement>(): [RefObject<T | null>, boolean] => {
	const ref = useRef<T>(null);
	const [scrolled, setScrolled] = useState(false);

	useEffect(() => {
		const parent = ref.current ? scrollParentOf(ref.current) : null;
		if (parent == null) return;
		const update = () => setScrolled(parent.scrollTop > 0);
		// The scroller can already be scrolled when this mounts.
		update();
		parent.addEventListener('scroll', update, { passive: true });
		return () => parent.removeEventListener('scroll', update);
	}, []);

	return [ref, scrolled];
};
