// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { useScrolled } from '@/hooks/useScrolled';

/**
 * A page's title row (and toolbar), held at the top while the page scrolls
 * beneath it, like the Glossary's toolbar. Its divider is invisible until the
 * page has scrolled, so at the top it reads as part of the page. It belongs as
 * the first child of a scroller with 40px padding, which it bleeds out of so
 * its background and divider reach the edges.
 */
export const StickyPageHeader = ({
	children,
	contentClassName = '',
	className = '',
}: {
	children: ReactNode;
	/** Width of the content column the page below it uses, e.g. `max-w-[900px]`, so the two line up. */
	contentClassName?: string;
	/** Extra classes for the header itself, e.g. `-mb-5` to cancel a parent's gap beneath it. */
	className?: string;
}) => {
	const [ref, scrolled] = useScrolled<HTMLDivElement>();

	return (
		<div
			ref={ref}
			className={`sticky -top-10 z-10 -mx-10 -mt-10 border-b bg-surface-system px-10 pt-10 pb-5 ${className} ${
				scrolled ? 'border-divider' : 'border-transparent'
			}`}
		>
			<div className={`mx-auto w-full ${contentClassName}`}>{children}</div>
		</div>
	);
};
