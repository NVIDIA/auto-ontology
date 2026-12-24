// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Image from 'next/image';

import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { ButtonTheme, Size } from '@/enums/button';

type AnalysisEmptyStateProps = {
	title: string;
	/** Left out, there is no body text. */
	description?: string;
	/** Left out, there is no create button. */
	onCreate?: () => void;
	createLabel?: string;
};

/**
 * "AO-IL Empty State", Illustration type: the 684px art, a semibold title, a description and the
 * green action, 16px apart. The art is the design's own, shared with the Zones page.
 */
export const AnalysisEmptyState = ({
	title,
	description,
	onCreate,
	createLabel,
}: AnalysisEmptyStateProps) => (
	<div
		role="status"
		className="flex w-full flex-1 flex-col items-center justify-center gap-4 py-10 text-center"
	>
		<Image
			src="/empty-state/zones-light.svg"
			alt=""
			width={684}
			height={291}
			unoptimized
			className="block h-auto w-full max-w-[684px] dark:hidden"
		/>
		<Image
			src="/empty-state/zones-dark.svg"
			alt=""
			width={684}
			height={291}
			unoptimized
			className="hidden h-auto w-full max-w-[684px] dark:block"
		/>
		<div className="flex max-w-[520px] flex-col gap-2">
			<p className="text-sm font-semibold text-heading">{title}</p>
			{description != null && <p className="text-sm text-secondary">{description}</p>}
		</div>
		{onCreate != null && (
			<Button
				theme={ButtonTheme.Primary}
				size={Size.REGULAR}
				type="button"
				onClick={onCreate}
				iconPosition="left"
			>
				<Icon name={IconName.Analyses} className="h-6 w-6" />
				{createLabel}
			</Button>
		)}
	</div>
);
