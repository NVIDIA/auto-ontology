// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';

import { ELLIPSIS_HANDLED_ATTR, TOOLTIP_CLASS } from '@/common/Text';

const OPEN_DELAY_MS = 400;
// How many ancestors are checked: the pointer is usually over a child of the clipped line.
const MAX_DEPTH = 4;

type Shown = { text: string; left: number; top: number };

const isClipped = (el: HTMLElement): boolean => {
	// A label squeezed to nothing (the collapsed nav rail) is hidden, not clipped.
	if (el.clientWidth === 0) return false;
	const style = window.getComputedStyle(el);
	if (style.textOverflow === 'ellipsis' && style.overflow !== 'visible') {
		return el.scrollWidth > el.clientWidth;
	}
	// A multi-line clamp overflows downwards.
	if (style.webkitLineClamp !== undefined && style.webkitLineClamp !== 'none') {
		return el.scrollHeight > el.clientHeight + 1;
	}
	return false;
};

/** The nearest clipped element at or above `start` that has no tooltip of its own. */
const findClipped = (start: EventTarget | null): HTMLElement | null => {
	let el = start instanceof HTMLElement ? start : null;
	for (let depth = 0; el != null && depth <= MAX_DEPTH; depth += 1, el = el.parentElement) {
		if (el.hasAttribute(ELLIPSIS_HANDLED_ATTR)) return null;
		// Inputs and code editors keep their own text and native behaviour.
		if (el.matches('input, textarea, [role="tooltip"]')) return null;
		if (isClipped(el)) return el;
	}
	return null;
};

/**
 * One tooltip for every line the app clips with an ellipsis: hovering or focusing a clipped
 * line shows its full text, wherever the line is, without each caller wrapping it. Lines that
 * already carry a tooltip (`Text`) are marked and skipped.
 */
export const EllipsisTooltip = () => {
	const [shown, setShown] = useState<Shown | null>(null);

	useEffect(() => {
		let timer: number | undefined;
		let current: HTMLElement | null = null;

		const hide = () => {
			window.clearTimeout(timer);
			current = null;
			setShown(null);
		};

		const show = (target: EventTarget | null) => {
			const el = findClipped(target);
			if (el === current) return;
			hide();
			if (el == null) return;
			const text = el.textContent?.trim() ?? '';
			if (text === '') return;
			current = el;
			timer = window.setTimeout(() => {
				const rect = el.getBoundingClientRect();
				setShown({ text, left: rect.left, top: rect.bottom + 4 });
			}, OPEN_DELAY_MS);
		};

		const onOver = (event: PointerEvent) => show(event.target);
		const onFocus = (event: FocusEvent) => show(event.target);

		document.addEventListener('pointerover', onOver);
		document.addEventListener('focusin', onFocus);
		document.addEventListener('pointerdown', hide, true);
		document.addEventListener('keydown', hide, true);
		window.addEventListener('scroll', hide, true);
		return () => {
			window.clearTimeout(timer);
			document.removeEventListener('pointerover', onOver);
			document.removeEventListener('focusin', onFocus);
			document.removeEventListener('pointerdown', hide, true);
			document.removeEventListener('keydown', hide, true);
			window.removeEventListener('scroll', hide, true);
		};
	}, []);

	if (shown == null) return null;
	return createPortal(
		<div
			role="tooltip"
			className={`${TOOLTIP_CLASS} pointer-events-none fixed`}
			style={{ left: Math.max(8, shown.left), top: shown.top }}
		>
			{shown.text}
		</div>,
		document.body,
	);
};
