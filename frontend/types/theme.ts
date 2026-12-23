// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** The colour scheme preference. `device` follows the OS. */
export type ThemeMode = 'light' | 'dark' | 'device';

/** The icons the user menu paints from `public/user-menu/`. */
export type MenuIconName = 'user' | 'api-tokens' | 'theme' | 'sign-out' | 'chevron';

/** The accent colour the Action/* tokens take (Settings > Themes). `lime` is the default. */
export type AccentTheme =
	| 'lime'
	| 'sushi'
	| 'lagoon'
	| 'waterfall'
	| 'grass'
	| 'purple'
	| 'lollipop'
	| 'flamingo'
	| 'orange'
	| 'yellow'
	| 'black';
