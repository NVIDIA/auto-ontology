// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';
import { CertificationStatus } from '@/enums/certification';
import { Hint } from '@/common/Hint';

export type CertificationBadgeStatus = CertificationStatus | 'error';

/** Status text the badge shows, which a control wrapping one names itself with. */
export const CERTIFICATION_LABEL: Record<CertificationBadgeStatus, string> = {
	[CertificationStatus.Pending]: 'Pending Approval',
	[CertificationStatus.Partial]: 'Partially Certified',
	[CertificationStatus.Certified]: 'Certified',
	error: 'Error',
};

// "AO-IL Status Ribbon": the status colour for the text, the same colour at 20% behind it.
const PILL_CLASS: Record<CertificationBadgeStatus, string> = {
	[CertificationStatus.Certified]: 'border-transparent bg-success-bg text-success',
	[CertificationStatus.Partial]: 'border-transparent bg-warning-bg text-warning',
	[CertificationStatus.Pending]: 'border-transparent bg-link-hover-bg text-link-hover',
	error: 'border-transparent bg-error-bg text-error-text',
};

/**
 * The design system's "AO-IL Indication / Certification Status" icons, one per
 * state in each theme.
 */
/** The icon files `public/certification` holds; "error" is an attribute whose review found it incompatible. */
export type CertificationIconFile = 'certified' | 'partial' | 'pending' | 'error';

const AO_ICON_FILE: Record<CertificationBadgeStatus, CertificationIconFile> = {
	[CertificationStatus.Certified]: 'certified',
	[CertificationStatus.Partial]: 'partial',
	[CertificationStatus.Pending]: 'pending',
	error: 'error',
};

export const CertificationFileIcon = ({
	file,
	className = '',
}: {
	file: CertificationIconFile;
	className?: string;
}) => {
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

const AoCertificationIcon = ({
	status,
	className = '',
}: {
	status: CertificationBadgeStatus;
	className?: string;
}) => <CertificationFileIcon file={AO_ICON_FILE[status]} className={className} />;

export type CertificationBadgeProps = {
	status: CertificationBadgeStatus;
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
				className="pointer-events-none absolute bottom-full left-1/2 z-[1000] mb-1.5 -translate-x-1/2 whitespace-nowrap rounded-lg bg-surface-default p-2 text-sm leading-5 font-normal text-body opacity-0 shadow-menu transition-opacity duration-150 group-hover/cert:opacity-100 group-focus-visible/cert:opacity-100"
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
		<Hint text={title}>
			<span
				className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-1 text-xs font-semibold ${PILL_CLASS[status]} ${className}`}
			>
				<Icon name={IconName.Certification} className="h-6 w-6" />
				{title}
			</span>
		</Hint>
	);
};
