// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The header of a filter menu, as the design system's dropdown menu draws it:
 * "Filter By" in the secondary text colour, and the bulk action at the far end
 * as a hyperlink — link-coloured text, lighter on hover — rather than a button.
 *
 * It is one control rather than two because the two actions are never both
 * useful: with everything ticked there is nothing left to select, and with
 * nothing ticked nothing left to clear.
 */
export const FilterMenuHeader = ({
	allSelected,
	onBulk,
	disabled = false,
	roomy = false,
}: {
	allSelected: boolean;
	onBulk: () => void;
	disabled?: boolean;
	/** Taller, on the grey header fill, with a hairline beneath: the header of a menu that goes straight on to a search field. */
	roomy?: boolean;
}) => (
	<div
		className={`flex items-center justify-between gap-5 px-4 text-sm leading-5 whitespace-nowrap ${
			roomy
				? 'border-b border-[var(--color-menu-divider)] bg-surface-header py-3'
				: 'bg-surface-header pt-3 pb-1.5'
		}`}
	>
		<span className="text-secondary">Filter By</span>
		<button
			type="button"
			onClick={onBulk}
			disabled={disabled}
			className="cursor-pointer text-link transition-colors hover:text-link-hover focus-visible:text-link-hover focus-visible:outline-none disabled:cursor-default disabled:text-link/40"
		>
			{allSelected ? 'Deselect All' : 'Select All'}
		</button>
	</div>
);
