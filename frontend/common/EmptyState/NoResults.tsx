// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Image from 'next/image';

type NoResultsProps = {
	message?: string;
	className?: string;
};

/**
 * Search empty state: the animated "Global Search" placeholder from the AO design system
 * (Placeholders & Illustrations) with a one-line message. Light and dark artwork are
 * separate SVGs, because CSS-animated SVGs only animate when loaded as an image.
 */
export const NoResults = ({
	message = 'We’re sorry, no results found',
	className = '',
}: NoResultsProps) => (
	<div
		role="status"
		className={`flex w-full flex-col items-center justify-center gap-4 pb-16 text-center ${className}`}
	>
		<Image
			src="/empty-state/no-results-light.svg"
			alt=""
			width={359}
			height={166}
			unoptimized
			className="block dark:hidden"
		/>
		<Image
			src="/empty-state/no-results-dark.svg"
			alt=""
			width={359}
			height={166}
			unoptimized
			className="hidden dark:block"
		/>
		<p className="text-sm text-[#2b3036] dark:text-[#f0f0f3]">{message}</p>
	</div>
);
