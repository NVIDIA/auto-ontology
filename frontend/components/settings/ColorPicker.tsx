// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { TextInput } from '@/common/Input';
import { Popover } from '@/common/Popover';
import { ColorSwatch } from '@/components/settings/ColorSwatch';
import { ButtonTheme, Size } from '@/enums/button';

/**
 * The design system's "Color Picker" palette (AO-IL Dropdown Menus), in the
 * order it is drawn: six rows of five, from the lightest tint to the deepest.
 */
export const COLOR_PALETTE: readonly (readonly string[])[] = [
	['#fec929', '#a6c94d', '#82cbf2', '#d8b3d5', '#eab6cc'],
	['#f1aa26', '#88b04e', '#6bacdb', '#ba8fb9', '#e199b7'],
	['#e58923', '#6b994d', '#558fc4', '#9d6e9e', '#d87ca2'],
	['#da6721', '#4e854b', '#4473ad', '#825187', '#cf5d8e'],
	['#cf441e', '#337247', '#375898', '#673773', '#c73b7b'],
	['#c61d1b', '#126043', '#2d4084', '#502564', '#bf0e6c'],
];

const HEX_PATTERN = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i;

/** Normalises a typed colour to `#rrggbb`, or null when it is not a hex colour. */
const parseHex = (input: string): string | null => {
	const match = HEX_PATTERN.exec(input.trim());
	if (match == null) return null;
	const digits = match[1].toLowerCase();
	const full =
		digits.length === 3
			? digits
					.split('')
					.map((digit) => digit + digit)
					.join('')
			: digits;
	return `#${full}`;
};

type ColorPickerProps = {
	/** The chosen colour as a hex string. */
	value: string;
	onChange: (next: string) => void;
};

export const ColorPicker = ({ value, onChange }: ColorPickerProps) => {
	const [hex, setHex] = useState('');
	const parsed = parseHex(hex);
	const invalid = hex.trim() !== '' && parsed == null;

	return (
		<Popover
			className="shrink-0"
			panelClassName="w-[192px]"
			surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] shadow-menu"
			trigger={({ toggle }) => (
				<ColorSwatch
					// The colour is user data, so it cannot be a Tailwind class.
					style={{ backgroundColor: value }}
					size={Size.LARGE}
					onClick={toggle}
					aria-label="Pick Color"
					title="Pick Color"
				/>
			)}
		>
			{({ close }) => (
				<div>
					<div className="flex flex-col gap-2 p-3">
						{COLOR_PALETTE.map((row) => (
							<div key={row[0]} className="flex gap-3">
								{row.map((color) => (
									<button
										key={color}
										type="button"
										aria-label={`Color ${color}`}
										aria-pressed={value.toLowerCase() === color}
										title={color}
										onClick={() => {
											onChange(color);
											close();
										}}
										// The colour is design-system data, so it cannot be a Tailwind class.
										style={{ backgroundColor: color }}
										className="relative h-6 w-6 shrink-0 cursor-pointer rounded transition-transform hover:scale-110"
									>
										{value.toLowerCase() === color ? (
											<Icon
												name={IconName.Checked}
												className="absolute inset-0 h-6 w-6 text-white"
												aria-hidden
											/>
										) : null}
									</button>
								))}
							</div>
						))}
					</div>
					<div className="border-t border-[var(--color-menu-divider)] p-3">
						<div className="flex items-center gap-1">
							<TextInput
								size="small"
								className="min-w-0 flex-1"
								placeholder="Enter #hex"
								value={hex}
								error={invalid}
								aria-label="Hex colour"
								onChange={(event) => setHex(event.target.value)}
								onKeyDown={(event) => {
									if (event.key === 'Enter' && parsed != null) {
										event.preventDefault();
										onChange(parsed);
										setHex('');
										close();
									}
								}}
							/>
							<Button
								theme={ButtonTheme.Secondary}
								size={Size.SMALL}
								type="button"
								disabled={parsed == null}
								onClick={() => {
									if (parsed == null) return;
									onChange(parsed);
									setHex('');
									close();
								}}
							>
								Set
							</Button>
						</div>
					</div>
				</div>
			)}
		</Popover>
	);
};
