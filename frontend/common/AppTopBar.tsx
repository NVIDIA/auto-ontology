// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { BrandLogo, BrandName } from '@/common/Branding';
import { Breadcrumbs } from '@/common/Breadcrumbs';
import { GlobalSearch } from '@/common/GlobalSearch';
import { UserMenu } from '@/common/UserMenu';
import { useBreadcrumbs } from '@/contexts/BreadcrumbContext';

export const AppTopBar = ({ version }: { version?: string }) => {
	const { items, rightSlot } = useBreadcrumbs();

	return (
		<header className="flex h-[52px] shrink-0 items-center justify-between border-b border-[#e9eaea] bg-surface-default pl-3 pr-5 dark:border-[#3a3a43] dark:bg-[#202026]">
			<div className="flex min-w-0 items-center gap-3">
				<div className="flex size-9 shrink-0 items-center justify-center">
					<BrandLogo className="h-[21px] w-8" bundledSrc="/header/nvidia-eye.svg" />
				</div>
				<span className="hidden max-w-40 shrink-0 truncate text-sm font-semibold sm:inline">
					<BrandName />
				</span>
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
