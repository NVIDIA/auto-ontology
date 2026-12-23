// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';
import { CertificationStatus } from '@/enums/certification';

/** Status text the badge shows, which a control wrapping one names itself with. */
export const CERTIFICATION_LABEL: Record<CertificationStatus, string> = {
	[CertificationStatus.Pending]: 'Pending Approval',
	[CertificationStatus.Partial]: 'Partially Certified',
	[CertificationStatus.Certified]: 'Certified',
};

const PILL_CLASS: Record<CertificationStatus, string> = {
	[CertificationStatus.Certified]:
		'border-action/40 bg-action-light-hover text-action-fill dark:border-action/30 dark:bg-action-light-hover dark:text-action-text',
	[CertificationStatus.Partial]:
		'border-warning-bg bg-warning-bg text-body dark:border-warning-bg dark:bg-warning-bg dark:text-warning',
	[CertificationStatus.Pending]:
		'border-zinc-200 bg-zinc-100 text-secondary dark:border-zinc-700 dark:bg-zinc-800',
};

/**
 * The design system's "AO-IL Indication / Certification Status" icons, one per
 * state in each theme.
 */
const AO_ICON_FILE: Record<CertificationStatus, string> = {
	[CertificationStatus.Certified]: 'certified',
	[CertificationStatus.Partial]: 'partial',
	[CertificationStatus.Pending]: 'pending',
};

const AoCertificationIcon = ({
	status,
	className = '',
}: {
	status: CertificationStatus;
	className?: string;
}) => {
	const file = AO_ICON_FILE[status];
	/* Plain <img>s: static, fixed-size design icons that need no optimization. */
	/* eslint-disable @next/next/no-img-element */
	return (
		<>
			<img
				src={`/certification/${file}.svg`}
				alt=""
				aria-hidden
				width={24}
				height={24}
				className={`h-6 w-6 shrink-0 dark:hidden ${className}`}
			/>
			<img
				src={`/certification/${file}-dark.svg`}
				alt=""
				aria-hidden
				width={24}
				height={24}
				className={`hidden h-6 w-6 shrink-0 dark:block ${className}`}
			/>
		</>
	);
	/* eslint-enable @next/next/no-img-element */
};

export type CertificationBadgeProps = {
	status: CertificationStatus;
	/** Render only the colored icon (no pill / text). */
	iconOnly?: boolean;
	/**
	 * Set when an enclosing control already names the status and owns the focus.
	 * The icon then renders as a plain graphic: naming itself would repeat the
	 * control, and taking focus would nest a tab stop inside it.
	 */
	decorative?: boolean;
	/**
	 * Clear inside an element that is already a single tab stop, such as a
	 * clickable row. The icon keeps its name — which an enclosing widget folds
	 * into its own — but stops adding a tab stop of its own to every row.
	 */
	focusable?: boolean;
	className?: string;
};

export const CertificationBadge = ({
	status,
	iconOnly = false,
	decorative = false,
	focusable = true,
	className = '',
}: CertificationBadgeProps) => {
	const title = CERTIFICATION_LABEL[status];

	if (iconOnly) {
		// Named, so only a hover on this icon shows the tooltip: a plain `group` would
		// answer to any enclosing card or row that is one too.
		const tooltip = (
			<span
				aria-hidden
				className="pointer-events-none absolute bottom-full left-1/2 z-[1000] mb-1.5 -translate-x-1/2 whitespace-nowrap rounded-md border border-zinc-200 bg-white px-2 py-1 text-xs font-medium text-body opacity-0 shadow-lg transition-opacity duration-150 group-hover/cert:opacity-100 group-focus-visible/cert:opacity-100 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300"
			>
				{title}
			</span>
		);

		if (decorative) {
			return (
				<span className={`group/cert relative inline-flex shrink-0 ${className}`}>
					<AoCertificationIcon status={status} />
					{tooltip}
				</span>
			);
		}

		return (
			<span
				role="img"
				aria-label={title}
				// A status carried by colour alone has to be readable without a
				// mouse, which on its own the badge answers by taking focus to
				// reveal its tooltip.
				tabIndex={focusable ? 0 : undefined}
				className={`group/cert relative inline-flex shrink-0 rounded outline-none focus-visible:ring-2 focus-visible:ring-action/50 ${className}`}
			>
				<AoCertificationIcon status={status} />
				{tooltip}
			</span>
		);
	}

	return (
		<span
			title={title}
			className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-1 text-xs font-semibold ${PILL_CLASS[status]} ${className}`}
		>
			<Icon name={IconName.Certification} className="h-6 w-6" />
			{title}
		</span>
	);
};
