// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useState, type ReactNode } from 'react';
import { Icon, IconName } from '@/common/icons';

export type BackPanelLayoutProps = {
	panel: ReactNode;
	children: ReactNode;
	panelAriaLabel?: string;
	expandAriaLabel?: string;
	collapseAriaLabel?: string;
	className?: string;
	defaultCollapsed?: boolean;
	expandedWidthClass?: string;
	collapsedWidthClass?: string;
};

const PanelCollapseToggle = ({
	collapsed,
	onToggle,
	expandAriaLabel,
	collapseAriaLabel,
}: {
	collapsed: boolean;
	onToggle: () => void;
	expandAriaLabel: string;
	collapseAriaLabel: string;
}) => (
	<button
		type="button"
		onClick={onToggle}
		aria-label={collapsed ? expandAriaLabel : collapseAriaLabel}
		className="flex h-8 w-8 cursor-pointer items-center justify-center rounded text-[#2b3036] transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text dark:text-[#f0f0f3] focus-visible:outline-none"
	>
		<Icon
			name={collapsed ? IconName.CollapseRight : IconName.CollapseLeft}
			className="h-6 w-6"
			aria-hidden
		/>
	</button>
);

export const BackPanelLayout = ({
	panel,
	children,
	panelAriaLabel,
	expandAriaLabel = 'Expand panel',
	collapseAriaLabel = 'Collapse panel',
	className = '',
	defaultCollapsed = false,
	expandedWidthClass = 'w-[296px]',
	collapsedWidthClass = 'w-8',
}: BackPanelLayoutProps) => {
	const [collapsed, setCollapsed] = useState(defaultCollapsed);
	const toggleCollapsed = useCallback(() => setCollapsed((c) => !c), []);

	return (
		<div className={`flex h-full w-full bg-surface-default dark:bg-[#0b0b0d] ${className}`}>
			<aside
				className={`flex h-full shrink-0 flex-col border-r border-zinc-200 bg-surface-default dark:border-zinc-800 dark:bg-zinc-950 ${collapsed ? collapsedWidthClass : expandedWidthClass}`}
			>
				{collapsed ? (
					<div className="flex h-full w-8 min-w-[32px] flex-col items-center bg-transparent pt-1">
						<PanelCollapseToggle
							collapsed
							onToggle={toggleCollapsed}
							expandAriaLabel={expandAriaLabel}
							collapseAriaLabel={collapseAriaLabel}
						/>
					</div>
				) : (
					<div className="flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-transparent">
						<div className="flex h-6 shrink-0 items-center justify-end border-b border-zinc-200/80 px-1 dark:border-zinc-700">
							<PanelCollapseToggle
								collapsed={false}
								onToggle={toggleCollapsed}
								expandAriaLabel={expandAriaLabel}
								collapseAriaLabel={collapseAriaLabel}
							/>
						</div>
						<div
							className="flex min-h-0 flex-1 flex-col overflow-hidden"
							aria-label={panelAriaLabel}
						>
							{panel}
						</div>
					</div>
				)}
			</aside>
			<div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">{children}</div>
		</div>
	);
};
