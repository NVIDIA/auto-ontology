// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { CertificationBadge, CERTIFICATION_LABEL } from '@/common/CertificationBadge';
import { Popover } from '@/common/Popover';
import { CertificationStatus } from '@/enums/certification';
import { Icon, IconName } from '@/common/icons';
import { fieldStatus } from '@/lib/certification';
import { Hint } from '@/common/Hint';

export type CertificationSelectProps = {
	/** Current value of the single boolean flag this control edits. */
	certified: boolean;
	/**
	 * Called with the newly selected value (Pending -> false, Certified -> true).
	 * A returned promise keeps the control in a saving state until it settles,
	 * so each control tracks its own write without the parent holding per-row state.
	 */
	onChange: (certified: boolean) => void | boolean | Promise<void | boolean>;
	/** When true, renders a read-only badge instead of the dropdown. */
	disabled?: boolean;
	/** Renders the full pill (icon + status text) instead of the icon-only badge. */
	showLabel?: boolean;
};

export const CertificationSelect = ({
	certified,
	onChange,
	disabled = false,
	showLabel = false,
}: CertificationSelectProps) => {
	const [saving, setSaving] = useState(false);
	const status = fieldStatus(certified);

	if (disabled) {
		return <CertificationBadge status={status} iconOnly={!showLabel} />;
	}

	const select = async (next: boolean) => {
		if (saving) return;
		setSaving(true);
		try {
			await onChange(next);
		} finally {
			setSaving(false);
		}
	};

	// The design's "Certified" dropdown, offering the two states a person can set.
	const choices = [
		{ certified: true, status: CertificationStatus.Certified },
		{ certified: false, status: CertificationStatus.Pending },
	];

	return (
		<Popover
			menu
			className="inline-flex items-center"
			panelClassName="min-w-[197px] overflow-hidden !border-0 !shadow-menu py-1.5"
			trigger={({ toggle }) => (
				<Hint
					text={
						saving
							? 'Saving Certification…'
							: `Set Certification (${CERTIFICATION_LABEL[status]})`
					}
				>
					<button
						type="button"
						// `aria-disabled` rather than `disabled`: the menu hands focus back to this
						// button as a choice is made, and a disabled button would drop it while the
						// save is pending. Activation is blocked here instead.
						onClick={(event) => {
							if (saving) return;
							toggle(event);
						}}
						aria-disabled={saving}
						// The badge inside is decorative, so the trigger has to name the
						// status it is about to change as well as the action.
						aria-label={
							saving
								? 'Saving Certification…'
								: `Set Certification (${CERTIFICATION_LABEL[status]})`
						}
						className={`group inline-flex items-center gap-1 rounded-lg transition-colors ${saving ? '' : 'hover:bg-action-light-hover'} ${saving ? 'cursor-default opacity-70' : 'cursor-pointer'}`}
					>
						<CertificationBadge status={status} iconOnly={!showLabel} decorative />
						{/* No spinner: swapping the arrow for one moves the cell as the save starts. */}
						<Icon
							name={IconName.ArrowDownFull}
							className="h-6 w-6 shrink-0 text-body transition-colors group-hover:text-action-text"
						/>
					</button>
				</Hint>
			)}
		>
			{({ close }) => (
				<div role="menu">
					{choices.map((choice) => (
						<button
							key={choice.status}
							type="button"
							role="menuitemradio"
							aria-checked={certified === choice.certified}
							onClick={() => {
								close();
								void select(choice.certified);
							}}
							className="flex h-8 w-full items-center justify-between gap-4 pr-2 pl-3 text-left text-sm whitespace-nowrap text-body transition-colors hover:bg-action-light-hover hover:text-action-text"
						>
							<span className="flex items-center gap-1">
								<CertificationBadge status={choice.status} iconOnly decorative />
								{CERTIFICATION_LABEL[choice.status]}
							</span>
							{certified === choice.certified ? (
								<Icon name={IconName.Checked} className="h-6 w-6 shrink-0" />
							) : null}
						</button>
					))}
				</div>
			)}
		</Popover>
	);
};
