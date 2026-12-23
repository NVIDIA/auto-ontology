// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useLayoutEffect, useRef, useState } from 'react';
import { Tooltip } from '@nvidia/foundations-react-core';
import { TOOLTIP_CLASS } from '@/common/Text';

const PILL =
	'inline-flex h-6 shrink-0 items-center rounded-lg bg-[var(--color-action-selected)] px-2 text-sm text-action-text';
const GAP = 4;

/**
 * "AO-IL Tags" in one line that takes the width it is given: the tags that fit, then a "…"
 * pill whose tooltip lists the rest. Plain pills, with no outline, and not links.
 */
export const TagOverflow = ({ tags }: { tags: string[] }) => {
	const boxRef = useRef<HTMLSpanElement>(null);
	const measureRef = useRef<HTMLSpanElement>(null);
	const [visible, setVisible] = useState(tags.length);

	useLayoutEffect(() => {
		const box = boxRef.current;
		const measure = measureRef.current;
		if (box == null || measure == null) return;
		const fit = () => {
			const widths = Array.from(measure.children).map(
				(child) => (child as HTMLElement).offsetWidth,
			);
			const total = widths.reduce((sum, w) => sum + w, 0) + GAP * (widths.length - 1);
			if (total <= box.clientWidth) {
				setVisible(widths.length);
				return;
			}
			// Leave room for the "…" pill (a 24px-wide pill plus its gap).
			const room = box.clientWidth - 24 - GAP;
			let used = 0;
			let count = 0;
			for (const w of widths) {
				if (used + w > room) break;
				used += w + GAP;
				count += 1;
			}
			setVisible(count);
		};
		fit();
		const observer = new ResizeObserver(fit);
		observer.observe(box);
		return () => observer.disconnect();
	}, [tags]);

	const hidden = tags.slice(visible);
	if (tags.length === 0)
		return <span className="inline-flex h-6 items-center text-sm text-disabled">None</span>;
	return (
		<span ref={boxRef} className="relative block w-full min-w-0 overflow-hidden">
			{/* Measures every tag at its natural width; never seen. */}
			<span
				ref={measureRef}
				aria-hidden
				className="pointer-events-none invisible absolute top-0 left-0 inline-flex items-center gap-1 whitespace-nowrap"
			>
				{tags.map((tag) => (
					<span key={tag} className={PILL}>
						{tag}
					</span>
				))}
			</span>
			<span className="inline-flex items-center gap-1 whitespace-nowrap">
				{tags.slice(0, visible).map((tag) => (
					<span key={tag} className={PILL}>
						{tag}
					</span>
				))}
				{hidden.length > 0 ? (
					<Tooltip
						slotContent={hidden.join(', ')}
						side="bottom"
						align="start"
						className={TOOLTIP_CLASS}
					>
						<span
							className={`${PILL} w-6 justify-center px-0`}
							aria-label={hidden.join(', ')}
						>
							…
						</span>
					</Tooltip>
				) : null}
			</span>
		</span>
	);
};
