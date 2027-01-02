// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Checkbox } from '@/common/Checkbox';

import { EmptyState } from '@/common/EmptyState';
import { IconName } from '@/common/icons';
import { EmptyStateVariant } from '@/enums/emptyState';
import { buildSelectableDatabaseItems } from './selectableDatabases';

export type ConnectionSelectDataStepProps = {
	availableDatabases: string[];
	selectedDatabases: string[];
	/**
	 * Saved allowlist entries so unchecking an unavailable entry keeps it
	 * visible (unchecked) until the form is saved.
	 */
	savedDatabases?: string[];
	/** Render saved/selected entries absent from discovery as `(unavailable)`. */
	showUnavailable?: boolean;
	onSelectionChange: (databases: string[]) => void;
};

export const ConnectionSelectDataStep = ({
	availableDatabases,
	selectedDatabases,
	savedDatabases = [],
	showUnavailable = false,
	onSelectionChange,
}: ConnectionSelectDataStepProps) => {
	const items = buildSelectableDatabaseItems(
		availableDatabases,
		selectedDatabases,
		savedDatabases,
		showUnavailable,
	);

	if (items.length === 0) {
		return (
			<EmptyState
				variant={EmptyStateVariant.Borderless}
				icon={IconName.Database}
				title="No Databases to Select"
				description="No databases were discovered for this connection. You can still create it and run ingest later."
				className="min-h-[360px]"
			/>
		);
	}

	const toggle = (name: string, checked: boolean) => {
		if (checked) {
			if (!selectedDatabases.includes(name)) {
				onSelectionChange([...selectedDatabases, name]);
			}
		} else {
			onSelectionChange(selectedDatabases.filter((d) => d !== name));
		}
	};

	return (
		<div className="flex flex-col gap-2 p-2">
			<p className="text-sm text-body dark:text-secondary">
				Select databases or schemas to include in the catalog.
			</p>
			<ul className="flex max-h-[360px] flex-col gap-1 overflow-y-auto rounded-lg border border-divider p-2">
				{items.map(({ name, available }) => (
					<li key={name}>
						<label className="flex cursor-pointer items-center gap-3 rounded-md px-2 py-2 hover:bg-action-light-hover">
							<Checkbox
								checked={selectedDatabases.includes(name)}
								onChange={(checked) => toggle(name, checked)}
								aria-label={available ? name : `${name} (unavailable)`}
							/>
							<span className="text-sm text-heading">{name}</span>
							{!available && (
								<span className="text-xs text-secondary">(unavailable)</span>
							)}
						</label>
					</li>
				))}
			</ul>
		</div>
	);
};
