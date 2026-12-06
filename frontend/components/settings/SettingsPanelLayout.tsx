// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { type ReactNode } from 'react';
import { SidePanelLayout } from '@/common/SidePanelLayout';
import { SettingsNav } from '@/components/settings/SettingsNav';

type SettingsPanelLayoutProps = {
	children: ReactNode;
	/** Passed straight to the nav, which drops Connections when it is set. */
	connectionsEnvManaged: boolean;
};

export const SettingsPanelLayout = ({
	children,
	connectionsEnvManaged,
}: SettingsPanelLayoutProps) => (
	<SidePanelLayout
		panelAriaLabel="Settings sections"
		expandAriaLabel="Expand settings menu"
		collapseAriaLabel="Collapse settings menu"
		panel={<SettingsNav connectionsEnvManaged={connectionsEnvManaged} />}
		collapsedPanel={<SettingsNav collapsed connectionsEnvManaged={connectionsEnvManaged} />}
		expandedWidthClass="w-[172px]"
		collapsedWidthClass="w-[33px]"
	>
		{/* The design system's System background behind every settings page. */}
		<div className="flex h-full min-h-0 min-w-0 flex-col bg-surface-system">{children}</div>
	</SidePanelLayout>
);
