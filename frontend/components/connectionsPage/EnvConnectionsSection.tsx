// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';
import { Tag } from '@/common/Tag';
import { SettingsSection } from '@/components/settings/SettingsSection';

export type EnvConnectionsSectionProps = {
	/** Reduced to `scheme://user:***` by the backend — never a raw credential. */
	connectionStrings: string[];
	error?: string | null;
};

const HINT =
	'These connections come from the CONNECTION_STRINGS environment variable. To add, change or remove one, update your deployment config. Passwords are hidden.';

export const EnvConnectionsSection = ({
	connectionStrings,
	error = null,
}: EnvConnectionsSectionProps) => (
	<SettingsSection
		title="Connection Strings"
		hint={HINT}
		action={<Tag label="Managed by your deployment" />}
		bodyClassName="flex flex-col gap-3"
	>
		{error ? (
			<p className="text-sm text-secondary">Couldn’t load the connection strings. {error}</p>
		) : connectionStrings.length === 0 ? (
			<p className="text-sm text-secondary">No connection strings are configured.</p>
		) : (
			<ul className="flex w-full flex-col gap-3">
				{connectionStrings.map((connectionString, index) => (
					<li
						key={`${index}:${connectionString}`}
						className="flex items-center gap-2 rounded-lg border border-divider bg-surface-default px-4 py-3"
					>
						<Icon name={IconName.Database} className="h-6 w-6 shrink-0 text-body" />
						<code className="min-w-0 flex-1 font-mono text-sm break-all text-heading select-all">
							{connectionString}
						</code>
					</li>
				))}
			</ul>
		)}
	</SettingsSection>
);
