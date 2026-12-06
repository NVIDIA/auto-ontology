// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useRef } from 'react';
import { Breadcrumbs } from '@/common/Breadcrumbs';
import { GlobalSearch } from '@/common/GlobalSearch';
import { UserMenu } from '@/common/UserMenu';
import { useBreadcrumbs } from '@/contexts/BreadcrumbContext';
import { launchConfetti } from '@/lib/confetti';

const LOGO_CLICKS_FOR_CONFETTI = 3;
// Clicks further apart than this start a new count.
const LOGO_CLICK_WINDOW_MS = 1500;

export const AppTopBar = ({ version }: { version?: string }) => {
	const { items, rightSlot } = useBreadcrumbs();
	const logoClicks = useRef({ count: 0, last: 0 });

	// Three quick clicks on the logo is an easter egg.
	const handleLogoClick = () => {
		const now = Date.now();
		const clicks = logoClicks.current;
		clicks.count = now - clicks.last > LOGO_CLICK_WINDOW_MS ? 1 : clicks.count + 1;
		clicks.last = now;
		if (clicks.count >= LOGO_CLICKS_FOR_CONFETTI) {
			clicks.count = 0;
			launchConfetti();
		}
	};

	return (
		<header className="flex h-[52px] shrink-0 items-center justify-between border-b border-[#e9eaea] bg-surface-default pl-3 pr-5 dark:border-[#3a3a43] dark:bg-[#202026]">
			<div className="flex min-w-0 items-center gap-3">
				<button
					type="button"
					onClick={handleLogoClick}
					aria-label="NVIDIA"
					className="flex size-9 shrink-0 cursor-default items-center justify-center"
				>
					{/* Plain <img>: a static, fixed-size logo that needs no optimization. */}
					{/* eslint-disable-next-line @next/next/no-img-element */}
					<img src="/header/nvidia-eye.svg" alt="" width={32} height={21} />
				</button>
				<Breadcrumbs items={items} />
			</div>
			<div className="flex shrink-0 items-center gap-3">
				{rightSlot ? <div className="flex items-center gap-2">{rightSlot}</div> : null}
				<GlobalSearch />
				<UserMenu version={version} />
			</div>
		</header>
	);
};
