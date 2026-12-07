// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { AccentTheme } from '@/types/theme';

export const DEFAULT_ACCENT: AccentTheme = 'lime';

/**
 * The themes in the order the design lays them out. The colours themselves live
 * in globals.css under `[data-accent='<id>']`, so a card can preview its own.
 */
export const ACCENT_THEMES: readonly { id: AccentTheme; label: string }[] = [
	{ id: 'sushi', label: 'Sushi Lover' },
	{ id: 'lagoon', label: 'The Blue Lagoon' },
	{ id: 'waterfall', label: 'Waterfall Blue' },
	{ id: 'lime', label: 'Lime is Fine (Default)' },
	{ id: 'purple', label: 'Purple Jam' },
	{ id: 'lollipop', label: 'Lollipop Pink' },
	{ id: 'flamingo', label: 'Flamingo Pink' },
	{ id: 'orange', label: 'Wanna Orange?' },
	{ id: 'yellow', label: 'Go Team Yellow' },
];

export const isAccentTheme = (v: string | null): v is AccentTheme =>
	ACCENT_THEMES.some((t) => t.id === v);
