// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useLocale } from './useLocale';
import { createTranslator, type Translate } from '@/i18n/translate';

/**
 * The translator for the language on screen.
 *
 * Reads the locale from the store rather than taking it as a prop, so a
 * component does not have to be passed the language to be drawn in it: the
 * hook re-renders when the choice changes, which is what makes the switch
 * immediate rather than a reload.
 */
export const useTranslate = (): Translate => {
	const locale = useLocale();
	return createTranslator(locale);
};
