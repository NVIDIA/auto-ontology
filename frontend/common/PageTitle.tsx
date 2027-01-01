// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Link from 'next/link';
import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';
import { TOOLBAR_BUTTON } from '@/common/SortMenu';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';

type PageTitleProps = {
	icon: IconName;
	children: string;
	/** Adds the bordered back button ahead of the icon, as on a tag's page. */
	back?: { href: string; label: string };
	className?: string;
};

/** The page title every list page opens with: the page's icon and name, as on the settings pages. */
export const PageTitle = ({ icon, children, back, className = '' }: PageTitleProps) => (
	<div
		className={`flex h-9 min-w-0 items-center ${back != null ? 'gap-2' : 'gap-3'} ${className}`}
	>
		{back != null && (
			<Hint text={`Go back to ${back.label}`}>
				<Link
					href={back.href}
					aria-label={`Go back to ${back.label}`}
					className={`inline-flex shrink-0 items-center justify-center transition-colors ${TOOLBAR_BUTTON}`}
				>
					<Icon name={IconName.ChevronDoubleLeft} className="h-6 w-6" />
				</Link>
			</Hint>
		)}
		<Icon name={icon} className="h-6 w-6 shrink-0 text-body" />
		<Text as="h1" variant={TextVariant.PageTitle}>
			{children}
		</Text>
	</div>
);
