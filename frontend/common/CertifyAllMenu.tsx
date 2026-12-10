// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { CertificationBadge, CERTIFICATION_LABEL } from '@/common/CertificationBadge';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { Toast } from '@/common/Toast';
import { ToastVariant } from '@/enums/toast';
import { CertificationStatus } from '@/enums/certification';
import { Hint } from '@/common/Hint';

type CertifyAllMenuProps = {
	/**
	 * Applies one state to every row the person may certify. A returned promise keeps the
	 * control in a saving state until it settles.
	 */
	onApply: (certified: boolean) => void | Promise<void>;
	/** A rejected promise shows its message in an error toast, e.g. when some rows fail to save. */
};

const CHOICES = [
	{ label: 'Certify All', certified: true, status: CertificationStatus.Certified },
	{
		label: `${CERTIFICATION_LABEL[CertificationStatus.Pending]} All`,
		certified: false,
		status: CertificationStatus.Pending,
	},
];

/**
 * A table title row's bulk certification control, beside its Sort button: the certification
 * icon with a drop-down arrow, offering Certify All and Pending Approval All.
 */
export const CertifyAllMenu = ({ onApply }: CertifyAllMenuProps) => {
	const [saving, setSaving] = useState(false);
	const [error, setError] = useState<string | null>(null);

	const apply = async (certified: boolean) => {
		if (saving) return;
		setSaving(true);
		setError(null);
		try {
			await onApply(certified);
		} catch (err) {
			setError(err instanceof Error ? err.message : 'Failed to update certification');
		} finally {
			setSaving(false);
		}
	};

	return (
		<>
			<Toast
				open={error !== null}
				message={error ?? ''}
				variant={ToastVariant.Error}
				onClose={() => setError(null)}
			/>
			<Popover
				menu
				className="flex items-center"
				panelClassName="min-w-[197px] overflow-hidden !border-0 !shadow-menu py-1.5"
				trigger={({ open, toggle }) => (
					<Hint text={saving ? 'Saving Certification…' : 'Certify All'}>
						<button
							type="button"
							onClick={(event) => {
								if (saving) return;
								toggle(event);
							}}
							aria-label="Certify All"
							aria-haspopup="menu"
							aria-expanded={open}
							// `aria-disabled` rather than `disabled`, so the focus survives the save.
							aria-disabled={saving}
							className={`group inline-flex h-6 items-center gap-1 rounded text-body transition-colors ${saving ? 'cursor-default opacity-70' : 'cursor-pointer hover:bg-action-light-hover hover:text-action-text'}`}
						>
							<Icon name={IconName.CertificationMark} className="h-6 w-6 shrink-0" />
							<Icon name={IconName.ArrowDownFull} className="h-6 w-6 shrink-0" />
						</button>
					</Hint>
				)}
			>
				{({ close }) => (
					<div role="menu">
						{CHOICES.map((choice) => (
							<button
								key={choice.status}
								type="button"
								role="menuitem"
								onClick={() => {
									close();
									void apply(choice.certified);
								}}
								className="flex h-8 w-full items-center gap-1 pr-2 pl-3 text-left text-sm whitespace-nowrap text-body transition-colors hover:bg-action-light-hover hover:text-action-text"
							>
								<CertificationBadge status={choice.status} iconOnly decorative />
								{choice.label}
							</button>
						))}
					</div>
				)}
			</Popover>
		</>
	);
};
